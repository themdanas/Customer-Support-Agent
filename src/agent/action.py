from __future__ import annotations
from typing import Any
from src.agent.observability.logger import with_logging
from src.agent.state import ActionResult, ConversationStatus, EscalationRecord, EscalationPriority
from src.agent.retrieval import _get_order_id_from_record, _get_order_status_from_record, order_belongs_to_customer
from src.agent.tools.order_tools import (
    initiate_refund,
    change_shipping_address,
    report_lost_package,
    report_damaged_item,
    check_order_status,
)
from src.agent.tools.customer_tools import (
    get_customer_profile,
    get_customer_orders,
    check_repeat_contact_escalation,
)
from src.agent.tools.vision_tools import inspect_damage_photo

TOOL_REGISTRY = {
    "initiate_refund": initiate_refund,
    "intiate_refund": initiate_refund,  # Backwards compatibility alias
    "change_shipping_address": change_shipping_address,
    "report_lost_package": report_lost_package,
    "report_damaged_item": report_damaged_item,
    "inspect_damage_photo": inspect_damage_photo,
    "check_order_status": check_order_status,
    "get_customer_profile": get_customer_profile,
    "get_customer_orders": get_customer_orders,
    "check_repeat_contact_escalation": check_repeat_contact_escalation,
}
ORDER_TOOLS = {
    "initiate_refund", "intiate_refund", "change_shipping_address", "report_lost_package",
    "report_damaged_item", "check_order_status", "check_repeat_contact_escalation",
}
CUSTOMER_TOOLS = {"get_customer_profile", "get_customer_orders"}


@with_logging("action")
def action_node(state: dict) -> dict:
    """
    Executes tool calls specified by the reasoner node with deterministic guardrails.
    If the tool execution requires human escalation (e.g. policy violations, high refund amounts,
    lost package claims), flags the state with an EscalationRecord so the conditional router
    routes the thread into the human_approval node.
    """
    decision = state.get("decision")
    if not decision:
        return {**state}

    tool_name = (
        getattr(decision, "tool_name", None)
        or (decision.get("tool_name") if isinstance(decision, dict) else None)
    )
    tool_args = dict(
        getattr(decision, "tool_args", {})
        or (decision.get("tool_args", {}) if isinstance(decision, dict) else {})
    )

    # Automatic parameter enrichment from state context
    order_ctx = state.get("order_context")
    resolved_id = _get_order_id_from_record(order_ctx)
    customer_id = state.get("customer_id")
    denied = None
    if tool_name in ORDER_TOOLS:
        target_id = tool_args.get("order_id") or resolved_id
        if not (
            resolved_id
            and str(target_id).lower() == resolved_id.lower()
            and order_belongs_to_customer(order_ctx, customer_id)
        ):
            denied = "Please provide an order ID associated with your account."
        else:
            tool_args["order_id"] = resolved_id
    elif tool_name in CUSTOMER_TOOLS:
        if not customer_id:
            denied = "Please verify your customer account."
        else:
            tool_args["customer_id"] = customer_id

    if tool_name == "report_damaged_item":
        tool_args["image_source"] = state.get("image_source")
        tool_args["photo_provided"] = bool(tool_args["image_source"])
    elif tool_name == "inspect_damage_photo":
        if not state.get("image_source"):
            denied = "Please attach a photo to inspect."
        else:
            tool_args = {"image_source": state["image_source"]}

    tool_fn = TOOL_REGISTRY.get(tool_name)
    if denied:
        action_result = ActionResult(tool_name=tool_name, success=False, output=denied)
    elif tool_fn is None:
        action_result = ActionResult(
            tool_name=tool_name or "unknown",
            success=False,
            output=f"No tool registered for '{tool_name}'.",
            requires_escalation=True,
            escalation_reason=f"Unrecognized tool requested by reasoner: '{tool_name}'.",
        )
    else:
        try:
            if tool_name in ORDER_TOOLS:
                fresh_order = check_order_status(resolved_id)
                if not order_belongs_to_customer(fresh_order, customer_id):
                    order_ctx = None
                    raw_result = {
                        "tool_name": tool_name,
                        "success": False,
                        "output": "Please provide an order ID associated with your account.",
                    }
                elif tool_name == "check_order_status":
                    order_ctx = fresh_order
                    status = _get_order_status_from_record(fresh_order)
                    raw_result = f"Your order is currently {status}." if status else "The order status is unavailable."
                else:
                    raw_result = tool_fn(**tool_args)
            else:
                raw_result = tool_fn(**tool_args)
            if tool_name == "inspect_damage_photo":
                verified = raw_result.get("verified") is True
                raw_result = {
                    "tool_name": tool_name,
                    "success": verified,
                    "output": raw_result.get("summary", "The photo could not be verified."),
                    "requires_escalation": not verified,
                    "escalation_reason": None if verified else "Visual damage verification unconfirmed.",
                }
            if isinstance(raw_result, dict) and "tool_name" in raw_result:
                action_result = ActionResult(**raw_result)
            else:
                action_result = ActionResult(
                    tool_name=tool_name,
                    success=True,
                    output=str(raw_result),
                    requires_escalation=False,
                )
        except Exception as e:
            action_result = ActionResult(
                tool_name=tool_name,
                success=False,
                output=f"Error executing tool '{tool_name}': {str(e)}",
                requires_escalation=True,
                escalation_reason=f"Tool exception: {str(e)}",
            )

    updates: dict[str, Any] = {
        "action_result": action_result,
        "order_context": order_ctx,
    }

    if action_result.requires_escalation:
        updates["status"] = ConversationStatus.PENDING_APPROVAL
        updates["escalation"] = EscalationRecord(
            reason=action_result.escalation_reason or "Tool forced escalation.",
            priority=EscalationPriority.MEDIUM,
            source_node="action",
        )

    # Refresh order_context if state-changing tool was executed
    if action_result.success and tool_name in ("change_shipping_address", "initiate_refund", "intiate_refund", "report_damaged_item"):
        try:
            refreshed = check_order_status(resolved_id)
            updates["order_context"] = refreshed if order_belongs_to_customer(refreshed, customer_id) else None
        except Exception:
            pass

    return {
        **state,
        **updates,
    }
