from __future__ import annotations

import logging
from uuid import NAMESPACE_URL, uuid5

from src.agent.persistence import get_connection_pool, requires_postgres
from src.agent.state import StepLog

logger = logging.getLogger(__name__)


def persist_turn_trace(conversation_id: str | None, trace: list[StepLog]) -> None:
    if not conversation_id:
        return

    rows = []
    for entry in reversed(trace):
        step = StepLog.model_validate(entry)
        step_id = uuid5(
            NAMESPACE_URL, f"{conversation_id}/{step.node_name}/{step.started_at.isoformat()}"
        )
        # Historical checkpoints may contain raw exception messages or free-form summaries.
        rows.append((
            step_id, conversation_id, step.node_name, step.latency_ms,
            "node started", "node finished" if not step.error else "node interrupted or failed",
            "node interrupted or failed" if step.error else None, step.started_at,
        ))
        if step.node_name == "router":
            break

    try:
        # One multi-row statement is atomic and takes a single round trip.
        values = ", ".join(["(%s, %s, %s, %s, %s, %s, %s, %s)"] * len(rows))
        with get_connection_pool().connection(timeout=2) as conn:
            conn.execute(
                f"""
                INSERT INTO execution_traces
                    (id, conversation_id, node_name, latency_ms, input_summary,
                     output_summary, error, created_at)
                VALUES {values}
                ON CONFLICT (id) DO NOTHING
                """,
                [value for row in rows for value in row],
            )
    except Exception as exc:
        if requires_postgres():
            raise
        logger.debug("Could not persist execution trace (%s)", type(exc).__name__)
