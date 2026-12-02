from __future__ import annotations
from typing import Any
from src.agent.observability.logger import with_logging
from src.agent.state import ActionType, ConversationStatus


def _get_val(obj: Any, key: str, default: Any = None) -> Any:
    """Helper to safely access fields on both dicts and Pydantic models."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _finalize(state: dict, final_response: str, status: ConversationStatus) -> dict:
    """Appends assistant response to conversation messages and returns updated state."""
    existing_messages = list(state.get("messages") or [])
    assistant_msg = {"role": "assistant", "content": final_response}

    if not existing_messages or existing_messages[-1] != assistant_msg:
        updated_messages = existing_messages + [assistant_msg]
    else:
        updated_messages = existing_messages

    return {
        **state,
        "final_response": final_response,
        "status": status,
        "messages": updated_messages,
    }


@with_logging("response_builder")
def response_builder_node(state: dict) -> dict:
    decision = state.get("decision")
    if not decision:
        return _finalize(
            state,
            "I apologize, but I could not process your request at this time.",
            ConversationStatus.ESCALATED,
        )

    approval = state.get("approval_decision")
    action_result = state.get("action_result")

    # 1. Resumed from human supervisor approval flow
    if approval:
        approved = _get_val(approval, "approved", False)
        if approved:
            if action_result and _get_val(action_result, "refund_id"):
                msg = "Your refund request has been approved by the supervisor."
            else:
                msg = "Your request has been reviewed and approved."
            return _finalize(state, msg, ConversationStatus.RESOLVED)
        else:
            if state.get("public_api"):
                return _finalize(
                    state, "Your request was reviewed and declined.", ConversationStatus.RESOLVED,
                )
            reason = _get_val(approval, "reason") or "Policy limit exceeded"
            msg = f"Your request was reviewed and could not be approved: {reason}."
            return _finalize(state, msg, ConversationStatus.RESOLVED)

    # 2. Tool action execution result
    if action_result:
        requires_escalation = _get_val(action_result, "requires_escalation", False)
        escalation_reason = _get_val(action_result, "escalation_reason", None)
        success = _get_val(action_result, "success", False)
        output = _get_val(action_result, "output", "")

        if state.get("public_api"):
            if requires_escalation:
                return _finalize(
                    state, "Your request is pending supervisor review.", ConversationStatus.PENDING_APPROVAL,
                )
            tool_name = _get_val(action_result, "tool_name")
            if success and tool_name == "check_order_status" and state.get("order_context"):
                status = _get_val(state["order_context"], "status")
                status = getattr(status, "value", status)
                message = f"Your order is currently {status}."
            elif success:
                message = {
                    "initiate_refund": "Your demo refund was recorded.",
                    "intiate_refund": "Your demo refund was recorded.",
                    "change_shipping_address": "Your demo shipping address was updated.",
                    "report_damaged_item": "Your demo damage claim was verified.",
                    "inspect_damage_photo": "Visible damage was verified in the photo.",
                }.get(tool_name, "Your request was processed.")
            else:
                message = "I couldn't complete that request. Please check the details and try again."
            return _finalize(state, message, ConversationStatus.RESOLVED)

        if requires_escalation:
            msg = f"Your request requires human approval: {escalation_reason or 'Policy threshold exceeded.'}"
            return _finalize(state, msg, ConversationStatus.PENDING_APPROVAL)
        elif success:
            return _finalize(state, output, ConversationStatus.RESOLVED)
        else:
            if output.startswith("Please ") or "under company policy" in output.lower():
                msg = output
            else:
                msg = f"I was unable to complete that request: {output}"
            return _finalize(state, msg, ConversationStatus.RESOLVED)

    # 3. Direct answer or reasoner decision
    action_type = _get_val(decision, "action_type")

    if action_type == ActionType.ANSWER:
        draft = _get_val(decision, "draft_response")
        return _finalize(
            state,
            draft or "Your inquiry has been processed.",
            ConversationStatus.RESOLVED,
        )
    elif action_type == ActionType.ESCALATE:
        return _finalize(
            state,
            "I'm not able to resolve this directly — I've flagged it for a human agent to follow up with you shortly.",
            ConversationStatus.ESCALATED,
        )
    else:
        return _finalize(
            state,
            "This action isn't wired up yet in this phase.",
            ConversationStatus.ESCALATED,
        )
