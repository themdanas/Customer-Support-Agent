from __future__ import annotations
import time
import functools
from datetime import datetime, timezone

from langgraph.errors import GraphInterrupt

from src.agent.observability.tracer import persist_turn_trace
from src.agent.state import StepLog

def with_logging(node_name: str):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(state: dict) -> dict:
            started = datetime.now(timezone.utc)
            t0 = time.perf_counter()
            input_summary = f"intent={state.get('intent')}, messages={len(state.get('messages', []))}"
            error = None
            try:
                result = fn(state)
            except BaseException as exc:
                error = type(exc).__name__
                result = {}
                raise
            finally:
                latency_ms = (time.perf_counter() - t0) * 1000
                combined_view = {**state, **result}
                log = StepLog(
                    node_name=node_name,
                    started_at=started,
                    latency_ms=round(latency_ms, 2),
                    input_summary=input_summary,
                    output_summary=_summarize(combined_view, node_name),
                    error=error,
                )
                existing_trace = list(result.get("trace") or state.get("trace") or [])
                result = {**result, "trace": [*existing_trace, log]}
                if node_name == "response_builder" or error == GraphInterrupt.__name__:
                    persist_turn_trace(combined_view.get("conversation_id"), result["trace"])

            return result
        return wrapper
    return decorator

def _summarize(state: dict, node_name: str) -> str:
    if node_name == "router":
        return f"intent={state.get('intent')}"
    if node_name == "retrieval":
        order = state.get("order_context")
        return f"order_found={order is not None}"
    if node_name == "reasoner":
        d = state.get("decision")
        action_type = getattr(d, "action_type", None) or (d.get("action_type") if isinstance(d, dict) else None)
        return f"decision={action_type}"
    if node_name == "action":
        r = state.get("action_result")
        success = r.get("success") if isinstance(r, dict) else getattr(r, "success", None)
        return f"success={success}"
    if node_name == "human_approval":
        appr = state.get("approval_decision")
        approved = getattr(appr, "approved", None) if appr else None
        return f"approved={approved}"
    if node_name == "response_builder":
        return f"status={state.get('status')}"
    return "ok"

