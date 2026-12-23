from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Any

from src.agent.observability.logger import with_logging
from src.agent.tools.order_tools import (
    extract_order_id,
    check_order_status,
    most_recent_order_for_customer,
)

_POLICY_STORE = None


def _get_policy_store():
    global _POLICY_STORE
    if _POLICY_STORE is None:
        idx_path = Path("policy_index.pkl")
        if idx_path.exists():
            try:
                from src.agent.tools.policy_rag.vector_store import PolicyVectorStore
                _POLICY_STORE = PolicyVectorStore.load(str(idx_path))
            except Exception:
                _POLICY_STORE = None
    return _POLICY_STORE


def _get_order_id_from_record(order: Any) -> Optional[str]:
    """Safely extracts order_id from either a dict or an OrderRecord Pydantic model."""
    if not order:
        return None
    if isinstance(order, dict):
        val = order.get("order_id")
        return str(val) if val else None
    val = getattr(order, "order_id", None)
    return str(val) if val else None


def _get_order_status_from_record(order: Any) -> Optional[str]:
    """Safely extracts status string from either a dict or an OrderRecord Pydantic model."""
    if not order:
        return None
    status = order.get("status") if isinstance(order, dict) else getattr(order, "status", None)
    return getattr(status, "value", str(status)) if status else None


def _ticket_count(order_id: str) -> Optional[int]:
    try:
        from src.agent.tools.customer_tools import get_ticket_count_for_order
        return get_ticket_count_for_order(order_id)
    except Exception:
        return None


def _customer_profile(customer_id: str) -> Optional[dict]:
    try:
        from src.agent.tools.customer_tools import get_customer_profile
        return get_customer_profile(customer_id)
    except Exception:
        return None


def order_belongs_to_customer(order: Any, customer_id: Optional[str]) -> bool:
    owner = order.get("customer_id") if isinstance(order, dict) else getattr(order, "customer_id", None)
    return bool(customer_id and owner and str(owner).lower() == str(customer_id).lower())


@with_logging("retrieval")
def retrieval_node(state: dict) -> dict:
    """
    Enriches the graph state by fetching:
    1. Order context (from UUID in message, existing pinned state, or customer's most recent order).
    2. Repeat contact history (ticket count for the order to enforce escalation rules).
    3. Grounding policy chunks from the vector store based on semantic query.
    """
    intent = state.get("intent")
    messages = state.get("messages") or []
    last_msg_obj = messages[-1] if messages else {}
    last_message = (
        last_msg_obj.get("content", "") if isinstance(last_msg_obj, dict) else str(last_msg_obj)
    )
    customer_id = state.get("customer_id")
    existing_order = state.get("order_context")

    # 1. Order Context Retrieval
    explicit_order_id = extract_order_id(last_message) if last_message else None
    verified_order_id = _get_order_id_from_record(existing_order)
    pinned_order_id = state.get("order_lookup_id") or verified_order_id
    image_source = state.get("image_source")
    if explicit_order_id and pinned_order_id and explicit_order_id != pinned_order_id.lower():
        # A previous order's attachment cannot be evidence for the new target.
        image_source = last_msg_obj.get("image_source") if isinstance(last_msg_obj, dict) else None

    # Retry the customer's last explicit target after an unsuccessful lookup.
    if not explicit_order_id and not pinned_order_id and messages:
        for prev in reversed(messages[:-1]):
            prev_content = prev.get("content", "") if isinstance(prev, dict) and prev.get("role") == "user" else ""
            extracted = extract_order_id(prev_content)
            if extracted:
                explicit_order_id = extracted
                break

    target_order_id = explicit_order_id or pinned_order_id
    order = None
    lookup_error = None
    customer_profile = state.get("customer_profile")

    # Independent lookups run together, since each one is a round trip to the database.
    with ThreadPoolExecutor(max_workers=3) as executor:
        order_lookup = (
            executor.submit(check_order_status, target_order_id) if target_order_id and customer_id else None
        )
        ticket_lookup = executor.submit(_ticket_count, target_order_id) if order_lookup else None
        profile_lookup = (
            executor.submit(_customer_profile, customer_id) if customer_profile is None and customer_id else None
        )

    if target_order_id:
        if not customer_id:
            lookup_error = "Please select a customer account before I can verify this order."
        else:
            try:
                order = order_lookup.result()
            except Exception:
                lookup_error = "I couldn't reach the order database. Please try again shortly."
            if not lookup_error and not order_belongs_to_customer(order, customer_id):
                lookup_error = "I couldn't verify the supplied order ID for this account. Please check that you're using the account and order ID from the same order."

    # Fallback to customer's most recent order when intent implies an order inquiry
    if not target_order_id and intent in ("order_status", "refund_request") and customer_id:
        try:
            order = most_recent_order_for_customer(customer_id)
        except Exception:
            order = None

    if not order_belongs_to_customer(order, customer_id):
        order = None

    # 2. Contact History and Customer Profile Enrichment
    resolved_order_id = _get_order_id_from_record(order)
    ticket_count = 0
    if resolved_order_id:
        ticket_count = (
            ticket_lookup.result() if ticket_lookup and resolved_order_id == target_order_id
            else _ticket_count(resolved_order_id)
        )
        if ticket_count is None:
            ticket_count = (state.get("ticket_count") or 0) if resolved_order_id == verified_order_id else 0

    if profile_lookup:
        customer_profile = profile_lookup.result()

    # 3. Context-Aware Policy RAG Retrieval
    policy_context = list(state.get("policy_context") or [])
    store = _get_policy_store()
    if store and last_message:
        order_status_str = _get_order_status_from_record(order)
        query_parts = []
        if intent:
            query_parts.append(f"intent: {intent}")
        if order_status_str:
            query_parts.append(f"order status: {order_status_str}")
        query_parts.append(last_message)
        enriched_query = " | ".join(query_parts)

        try:
            policy_context = store.query(enriched_query, k=2)
        except Exception:
            try:
                policy_context = store.query(last_message, k=2)
            except Exception:
                pass

    # Return shallow copy of state merged with updated fields for dual-compatibility
    return {
        **state,
        "order_context": order,
        "order_lookup_id": (target_order_id or resolved_order_id),
        "order_lookup_error": lookup_error,
        "image_source": image_source,
        "ticket_count": ticket_count,
        "customer_profile": customer_profile,
        "policy_context": policy_context,
    }
