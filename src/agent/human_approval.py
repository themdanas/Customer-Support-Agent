from __future__ import annotations

from typing import Any
from uuid import NAMESPACE_URL, uuid5

from langgraph.types import Command, interrupt
from psycopg import OperationalError
from psycopg_pool import PoolTimeout

from src.agent.observability.logger import with_logging
from src.agent.persistence import get_connection_pool, get_thread_config, requires_postgres
from src.agent.state import ActionResult, ApprovalDecision, ConversationStatus, EscalationRecord, StepLog


def record_escalation_in_db(
    case_id: str,
    conversation_id: str,
    customer_id: str | None,
    order_id: str | None,
    escalation: EscalationRecord,
    action: ActionResult | None,
) -> str:
    """Create a review case once, even when LangGraph replays the interrupt node."""
    with get_connection_pool().connection(timeout=5) as conn, conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (case_id,))
        existing = conn.execute(
            "SELECT 1 FROM escalations WHERE escalation_id = %s", (case_id,)
        ).fetchone()
        if not existing:
            ticket_id = None
            if customer_id:
                ticket_id, = conn.execute(
                    """
                    INSERT INTO support_tickets (customer_id, order_id, subject, status)
                    VALUES (%s, %s, 'Supervisor review', 'escalated')
                    RETURNING ticket_id
                    """,
                    (customer_id, order_id),
                ).fetchone()
            conn.execute(
                """
                INSERT INTO escalations
                    (escalation_id, ticket_id, conversation_id, reason, priority,
                     source_node, action_name, refund_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (case_id, ticket_id, conversation_id, escalation.reason,
                 escalation.priority.value, escalation.source_node,
                 action.tool_name if action else None, action.refund_id if action else None),
            )
    return case_id


def resolve_case(case_id: str, review: ApprovalDecision) -> ApprovalDecision:
    """Commit the review, associated refund decision, and ticket closure together."""
    with get_connection_pool().connection(timeout=5) as conn, conn.transaction():
        row = conn.execute(
            """
            SELECT ticket_id, refund_id, approved, reviewer, review_notes, reviewed_at
            FROM escalations WHERE escalation_id = %s FOR UPDATE
            """,
            (case_id,),
        ).fetchone()
        if row is None:
            raise ValueError("Review case does not exist")
        ticket_id, refund_id, approved, reviewer, notes, reviewed_at = row
        if reviewed_at is not None:
            return ApprovalDecision(
                approved=approved, reviewer=reviewer, reason=notes, reviewed_at=reviewed_at
            )

        if refund_id:
            updated = conn.execute(
                "UPDATE refunds SET status = %s WHERE refund_id = %s AND status = 'requested'",
                ("approved" if review.approved else "rejected", refund_id),
            )
            if updated.rowcount != 1:
                raise ValueError("The case refund is no longer pending")
        conn.execute(
            """
            UPDATE escalations SET approved = %s, reviewer = %s, review_notes = %s,
                reviewed_at = %s WHERE escalation_id = %s
            """,
            (review.approved, review.reviewer, review.reason, review.reviewed_at, case_id),
        )
        conn.execute(
            "UPDATE support_tickets SET status = 'resolved', resolved_at = now() WHERE ticket_id = %s",
            (ticket_id,),
        )
    return review


@with_logging("human_approval")
def human_approval_node(state: dict) -> dict:
    action_data = state.get("action_result")
    action = ActionResult.model_validate(action_data) if action_data else None
    escalation_data = state.get("escalation") or {
        "reason": "Human approval required",
        "priority": "medium",
        "source_node": "action" if action else "reasoner",
    }
    escalation = EscalationRecord.model_validate(escalation_data)
    order = state.get("order_context")
    order_id = order.get("order_id") if isinstance(order, dict) else getattr(order, "order_id", None)
    conversation_id, customer_id = state.get("conversation_id"), state.get("customer_id")
    trace = state.get("trace") or []
    started_at = StepLog.model_validate(trace[-1]).started_at if trace else escalation.created_at
    case_id = str(uuid5(NAMESPACE_URL, f"review/{conversation_id}/{started_at.isoformat()}"))
    stored_case = None
    if conversation_id:
        try:
            stored_case = record_escalation_in_db(
                case_id, conversation_id, customer_id, order_id, escalation, action
            )
        except (OperationalError, PoolTimeout):
            if customer_id or requires_postgres():
                raise
    elif requires_postgres() or (action and action.refund_id):
        raise ValueError("A conversation is required for a durable review")

    review_response: dict[str, Any] = interrupt({
        "type": "human_approval_required",
        "case_id": case_id,
        "conversation_id": conversation_id,
        "customer_id": customer_id,
        "order_id": order_id,
        "reason": escalation.reason,
        "action_name": action.tool_name if action else "review",
        "action_output": action.output if action else "",
    })
    if review_response.get("case_id", case_id) != case_id:
        raise ValueError("Review does not match the pending case")
    review = ApprovalDecision(
        approved=review_response.get("approved", False),
        reason=review_response.get("notes", ""),
        reviewer=review_response.get("reviewer", "supervisor"),
    )
    if stored_case:
        review = resolve_case(stored_case, review)
    return {
        **state,
        "approval_case_id": case_id,
        "approval_decision": review,
        "status": ConversationStatus.RESOLVED,
    }


def resume_approval(
    app: Any,
    thread_id: str,
    approved: bool,
    reviewer: str = "supervisor",
    notes: str = "",
    *,
    case_id: str | None = None,
) -> dict:
    """Resume the current case, or return the committed result for a retry."""
    config = get_thread_config(thread_id)
    snapshot = app.get_state(config)
    if not snapshot.interrupts:
        completed_case = snapshot.values.get("approval_case_id")
        if completed_case and (case_id is None or case_id == completed_case):
            return app.invoke(None, config=config) if snapshot.next else snapshot.values
        raise ValueError("No matching pending or resolved review")
    pending, = snapshot.interrupts
    pending_case = pending.value.get("case_id")
    if case_id is not None and case_id != pending_case:
        raise ValueError("Review does not match the pending case")
    payload = {"approved": approved, "reviewer": reviewer, "notes": notes}
    if pending_case:
        payload["case_id"] = pending_case
    return app.invoke(Command(resume={pending.id: payload}), config=config)
