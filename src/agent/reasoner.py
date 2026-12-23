from __future__ import annotations
import re
from typing import Optional, Any
from src.agent.observability.logger import with_logging
from src.agent.llm_client import LLMClient
from src.agent.retrieval import _get_order_id_from_record
from src.agent.state import (
    ActionType, ConversationStatus, EscalationPriority, EscalationRecord, ReasonerDecision,
)


LEGAL_THREAT_RE = re.compile(
    r"\b(su(e|ing) (you|your|this company)|lawsuit|legal action|(my|a|an) (lawyer|attorney)|take you to court)\b",
    re.IGNORECASE,
)


def _build_reasoner_message(state: dict, messages: list[dict], image_source: Optional[str]) -> str:
    """
    Constructs a structured reasoner input combining pinned session facts, recent conversation
    history, and the current customer message.
    """
    if not messages:
        return ""

    last_msg = messages[-1]
    last_message = last_msg.get("content", "") if isinstance(last_msg, dict) else str(last_msg)

    if len(messages) <= 1:
        return last_message

    history_lines = []
    for msg in messages[-9:-1]:
        if not isinstance(msg, dict):
            continue
        role = "Customer" if msg.get("role") == "user" else "Agent"
        content = msg.get("content", "").strip()
        if content:
            history_lines.append(f"{role}: {content}")

    order_ctx = state.get("order_context")
    order_id = _get_order_id_from_record(order_ctx)

    context_header = [
        "=== CONVERSATION MEMORY & PINNED FACTS ===",
        f"Active Intent: {state.get('intent') or 'unknown'}",
        f"Pinned Order ID: {order_id or 'Not yet provided'}",
        f"Ticket Count on Order: {state.get('ticket_count', 0)}",
        f"Image Evidence in Session: {'Attached' if image_source else 'None'}",
        "--- Recent Conversation History ---",
        *history_lines,
        "==========================================",
        f"Current Customer Message: {last_message}",
    ]
    return "\n".join(context_header)


def make_reasoner_node(llm: LLMClient):
    @with_logging("reasoner")
    def reasoner_node(state: dict) -> dict:
        if state.get("order_lookup_error"):
            return {
                **state,
                "decision": ReasonerDecision(
                    action_type=ActionType.ANSWER,
                    rationale="Order verification is required before continuing.",
                    draft_response=state["order_lookup_error"],
                ),
            }
        messages = state.get("messages") or []
        image_source = state.get("image_source")
        reasoner_input = _build_reasoner_message(state, messages, image_source)

        if not image_source and messages:
            last_msg = messages[-1]
            if isinstance(last_msg, dict):
                image_source = last_msg.get("image_source")

        policy_texts = [
            c.text if hasattr(c, "text") else c.get("text", "")
            for c in state.get("policy_context", [])
        ]

        last_message = messages[-1].get("content", "") if messages and isinstance(messages[-1], dict) else ""
        if LEGAL_THREAT_RE.search(last_message):
            # Legal threats always reach a person, whatever the model would have decided.
            decision = ReasonerDecision(
                action_type=ActionType.ESCALATE, rationale="Customer mentioned legal action.",
            )
        else:
            try:
                decision = llm.decide(
                    message=reasoner_input,
                    order_context=state.get("order_context"),
                    policy_context=policy_texts,
                    image_source=image_source,
                )
            except TypeError:
                decision = llm.decide(
                    message=reasoner_input,
                    order_context=state.get("order_context"),
                    policy_context=policy_texts,
                )

        if decision.action_type == ActionType.ESCALATE:
            return {
                **state,
                "decision": decision,
                "status": ConversationStatus.PENDING_APPROVAL,
                "escalation": EscalationRecord(
                    reason=decision.rationale or "Supervisor review requested.",
                    priority=EscalationPriority.MEDIUM,
                    source_node="reasoner",
                ),
            }

        # Return shallow copy of state merged with updated fields for dual-compatibility
        return {
            **state,
            "decision": decision,
        }

    return reasoner_node


# Backwards compatibility alias
make_resaoner_node = make_reasoner_node
