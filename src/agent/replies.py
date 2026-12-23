"""Customer-facing wording for outcomes that are decided in Python rather than by the LLM."""
from __future__ import annotations

import re
from typing import Any

REFUND_TOOLS = {"initiate_refund", "intiate_refund"}
SHIPPING_ESTIMATE = "Standard delivery usually takes 3–7 business days from the order date"


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _status(order: Any) -> str:
    status = _get(order, "status")
    return str(getattr(status, "value", status) or "unknown")


def _date(value: Any) -> str:
    return f"{value:%B} {value.day}" if hasattr(value, "strftime") else ""


def order_status_reply(order: Any) -> str:
    status = _status(order)
    delivered = _date(_get(order, "delivered_at"))
    return {
        "pending": (
            "I'm sorry you're still waiting. Your order is pending, which means it hasn't shipped yet. "
            f"{SHIPPING_ESTIMATE}. While it's pending, I can still help you change the address or request a refund."
        ),
        "shipped": (
            "Good news: your order has shipped and is on its way to you. "
            f"{SHIPPING_ESTIMATE}. If it seems stuck or late, tell me and I'll get it looked into."
        ),
        "delivered": (
            f"Your order is marked as delivered{f' on {delivered}' if delivered else ''}. "
            "If it hasn't reached you, or something isn't right with it, I'm sorry. Tell me what happened and I'll help."
        ),
        "returned": "Your order is marked as returned. If you're waiting on a refund for it, I can help with that.",
        "refunded": (
            "Your order has been refunded. Refunds usually reach the original payment method within "
            "5–7 business days of approval."
        ),
    }.get(status, f"Your order is currently {status}. Tell me what you need and I'll do my best to help.")


def delivery_time_reply(order: Any) -> str:
    status = _status(order)
    if status not in ("pending", "shipped"):
        return order_status_reply(order)
    placed = _date(_get(order, "placed_at"))
    stage = "it hasn't shipped yet" if status == "pending" else "it has shipped and is on its way"
    return (
        f"I know waiting is frustrating, so here's what I can see: {stage}"
        f"{f', and you ordered it on {placed}' if placed else ''}. {SHIPPING_ESTIMATE}. "
        "I don't have an exact delivery date for this order, and I'd rather tell you that than guess."
    )


def order_detail_reply(order: Any) -> str:
    placed, total = _date(_get(order, "placed_at")), _get(order, "total_amount")
    facts = [f"it's {_status(order)}"]
    if total is not None:
        facts.append(f"the total is ${float(total):.2f}")
    if placed:
        facts.append(f"it was placed on {placed}")
    return (
        f"Of course. Here's everything I have on this order: {', '.join(facts)}. "
        "I don't have carrier or tracking details for it. "
        "I can help with a refund, an address change, or a damaged or missing item. Which would help most?"
    )


def pending_review_reply(state: dict) -> str:
    action = state.get("action_result")
    tool = _get(action, "tool_name")
    if tool in REFUND_TOOLS:
        opening = "I'm sorry this order didn't work out. A refund of this size needs a supervisor's approval, so I've sent it to one."
    elif tool == "report_lost_package":
        opening = "I'm sorry your package hasn't turned up. I've passed this to our team so they can investigate with the carrier."
    elif tool in ("report_damaged_item", "inspect_damage_photo"):
        opening = "I'm sorry your item arrived this way. I'd like a supervisor to look at your claim, so I've sent it to one."
    else:
        opening = "I'm sorry for the trouble. This needs a person's attention, so I've passed it to a supervisor."
    return f"{opening} You don't need to do anything else. Their decision will appear here."


def reviewed_reply(state: dict, approved: bool) -> str:
    action = state.get("action_result")
    refund = _get(action, "refund_id") or _get(action, "tool_name") in REFUND_TOOLS
    subject = "refund" if refund else "request"
    if approved:
        return f"Thanks for your patience. A supervisor has approved your {subject}."
    return (
        f"Thank you for waiting. A supervisor reviewed your {subject} and wasn't able to approve it. "
        "I'm sorry, I know that's not the answer you wanted. If you'd like to talk through other options, I'm here."
    )


def tool_result_reply(state: dict) -> str:
    """Describe a finished tool call without exposing its raw output."""
    action, order = state.get("action_result"), state.get("order_context")
    tool, output = _get(action, "tool_name"), _get(action, "output", "") or ""
    if _get(action, "success", False):
        if tool == "check_order_status" and order:
            return order_status_reply(order)
        if tool in REFUND_TOOLS:
            amount = (_get(state.get("decision"), "tool_args") or {}).get("amount")
            label = f"${float(amount):.2f} demo refund" if amount else "demo refund"
            return (
                f"I'm sorry this order didn't work out. I've recorded your {label}, so there's nothing more "
                "you need to do. This is a demo, so no real money moves."
            )
        return {
            "change_shipping_address": "All set. Your demo shipping address was updated, and the order hasn't shipped yet.",
            "report_damaged_item": (
                "I'm so sorry your item arrived damaged. Thank you for the photo. "
                "Your demo damage claim was verified, and you qualify for a replacement or a refund."
            ),
            "inspect_damage_photo": "Thank you for the photo. I can see the damage, and I'm sorry it arrived that way.",
        }.get(tool, "That's done. Is there anything else I can help you with?")

    if tool in REFUND_TOOLS and "already exists" in output:
        progress = (
            "It's with a supervisor for approval now. Once approved, refunds usually take 5–7 business days to arrive."
            if "requested" in output else
            "It's been approved, and refunds usually take 5–7 business days from approval to arrive."
        )
        amount = re.search(r"\$\d+\.\d{2}", output)
        return (
            f"I checked, and this order already has a {amount.group(0) + ' ' if amount else ''}refund, so I can't open a second one. {progress} "
            "I know the wait is frustrating, and I'm sorry about that."
        )
    if tool == "change_shipping_address" and order and _status(order) != "pending":
        return (
            f"I'm sorry, I can't change the address because your order is already {_status(order)}. "
            "If it's still on its way, the carrier may be able to redirect it, or you can refuse delivery so it comes back to us."
        )
    if tool == "report_damaged_item" and not state.get("image_source"):
        return "I'm sorry your item arrived damaged. Could you attach a photo of it? I need one to review your claim."
    if "order ID" in output:
        return "I'd like to help with that. Could you send me the order ID from your account so I can find the right order?"
    return "I'm sorry, I wasn't able to do that just now. Could you check the details and try again?"
