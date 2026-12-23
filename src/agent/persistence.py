from __future__ import annotations
import os
import time
from typing import Optional
from weakref import WeakKeyDictionary
from psycopg_pool import ConnectionPool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

_CHECKPOINT_TYPES = [
    ("src.agent.state", name)
    for name in (
        "ActionResult", "ActionType", "ApprovalDecision", "ConversationStatus",
        "EscalationPriority", "EscalationRecord", "OrderRecord", "OrderStatus",
        "PolicyChunk", "ReasonerDecision", "StepLog",
    )
] + [("src.agent.tools.policy_rag.vector_store", "PolicyChunk")]

def requires_postgres() -> bool:
    return os.getenv("SUPPORT_AGENT_REQUIRE_POSTGRES", "").lower() in {"1", "true"}


_POOL: Optional[ConnectionPool] = None
_LOCK_POOL: Optional[ConnectionPool] = None
_CHECK_INTERVAL = 30.0
_LAST_CHECKED: WeakKeyDictionary = WeakKeyDictionary()
_CHECKPOINTER: Optional[BaseCheckpointSaver] = None

def _check_connection(conn) -> None:
    """Health-check a connection at most every 30 seconds, since each check is a round trip."""
    now = time.monotonic()
    if now - _LAST_CHECKED.get(conn, float("-inf")) < _CHECK_INTERVAL:
        return
    ConnectionPool.check_connection(conn)
    _LAST_CHECKED[conn] = now


def get_connection_pool(database_url: Optional[str] = None) -> ConnectionPool:
    """Returns or creates a shared ConnectionPool for PostgreSQL checkpointing with automatic health-checking."""
    global _POOL
    if _POOL is None or _POOL.closed:
        url = database_url or os.environ.get(
            "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/support_agent"
        )
        _POOL = ConnectionPool(
            conninfo=url,
            min_size=4,
            max_size=10,
            check=_check_connection,
            reconnect_timeout=15.0,
            open=True,
            kwargs={"autocommit": True, "prepare_threshold": None},
        )
    return _POOL


def get_lock_pool() -> ConnectionPool:
    """Connections held for a whole request, kept apart so they cannot exhaust the graph's pool."""
    global _LOCK_POOL
    conninfo = get_connection_pool().conninfo
    if _LOCK_POOL is None or _LOCK_POOL.closed or _LOCK_POOL.conninfo != conninfo:
        if _LOCK_POOL and not _LOCK_POOL.closed:
            _LOCK_POOL.close()
        _LOCK_POOL = ConnectionPool(
            conninfo=conninfo, min_size=1, max_size=20, check=_check_connection,
            open=True, kwargs={"prepare_threshold": None},
        )
    return _LOCK_POOL


def close_connection_pool() -> None:
    """Closes the shared connection pools if open."""
    global _POOL, _LOCK_POOL, _CHECKPOINTER
    if _LOCK_POOL and not _LOCK_POOL.closed:
        _LOCK_POOL.close()
    _LOCK_POOL = None
    if _POOL and not _POOL.closed:
        _POOL.close()
    _POOL = None
    _CHECKPOINTER = None


def get_checkpointer(
    use_postgres: bool = True,
    database_url: Optional[str] = None,
    force_refresh: bool = False,
) -> BaseCheckpointSaver:
    """
    Returns an initialized LangGraph checkpointer.
    
    If use_postgres is True and database is reachable, returns an initialized
    PostgresSaver with auto-reconnecting pool. Falls back to MemorySaver if disabled
    or if connection fails.
    """
    global _CHECKPOINTER
    required = requires_postgres()
    if required and not use_postgres:
        raise ValueError("PostgreSQL checkpointing is required")
    if (
        _CHECKPOINTER is not None
        and not force_refresh
        and use_postgres == isinstance(_CHECKPOINTER, PostgresSaver)
    ):
        return _CHECKPOINTER

    serializer = JsonPlusSerializer(allowed_msgpack_modules=_CHECKPOINT_TYPES)
    if use_postgres:
        try:
            pool = get_connection_pool(database_url)
            saver = PostgresSaver(pool, serde=serializer)
            saver.setup()
            _CHECKPOINTER = saver
            return _CHECKPOINTER
        except Exception:
            if required:
                raise

    _CHECKPOINTER = MemorySaver(serde=serializer)
    return _CHECKPOINTER

def get_thread_config(thread_id: str) -> dict:
    """Standardizes LangGraph thread configuration dictionary."""
    return {"configurable": {"thread_id": str(thread_id)}}
