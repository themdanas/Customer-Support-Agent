from __future__ import annotations
import os
import re
import json
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Optional, Any

from src.agent.replies import SHIPPING_ESTIMATE, delivery_time_reply, order_detail_reply, order_status_reply
from src.agent.state import ActionType, ReasonerDecision

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "qwen/qwen3.8-27b"
# Fallback model in case the requested model is unavailable
FALLBACK_MODEL = "openai/gpt-oss-20b"


def load_env_file(path: str = ".env") -> None:
    """Lightweight .env loader that populates os.environ without requiring external packages."""
    from pathlib import Path
    p = Path(path)
    if not p.is_file():
        p = Path(__file__).resolve().parent.parent.parent / ".env"
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


load_env_file()


def _normalize_order_context(order_context: Any) -> Optional[dict]:
    """Converts OrderRecord Pydantic models or dicts into a clean, JSON-serializable dict."""
    if order_context is None:
        return None
    if isinstance(order_context, dict):
        return order_context
    if hasattr(order_context, "model_dump"):
        return order_context.model_dump(mode="json")
    if hasattr(order_context, "dict"):
        return order_context.dict()
    return {
        "order_id": getattr(order_context, "order_id", None),
        "customer_id": getattr(order_context, "customer_id", None),
        "status": getattr(order_context, "status", None),
        "total_amount": getattr(order_context, "total_amount", None),
        "placed_at": str(getattr(order_context, "placed_at", "")),
        "delivered_at": str(getattr(order_context, "delivered_at", "")),
        "items": getattr(order_context, "items", []),
    }


class LLMClient(ABC):
    """Abstract interface for LLM client providers."""

    @abstractmethod
    def classify_intent(self, message: str, labels: list[str]) -> str:
        """Classify a customer message into one of the allowed intent labels."""
        ...

    @abstractmethod
    def decide(
        self,
        message: str,
        order_context: dict | None,
        policy_context: list[str],
        image_source: Optional[str] = None,
    ) -> ReasonerDecision:
        """Analyze message, policy, and order state to decide on the next graph action."""
        ...


class MockLLMClient(LLMClient):
    """Deterministic mock client used for unit testing and offline development."""

    def classify_intent(self, message: str, labels: list[str]) -> str:
        text = message.lower()
        if any(w in text for w in ["where", "status", "track", "arrive", "package"]):
            return "order_status"
        if any(w in text for w in ["refund", "money_back", "money back", "return", "cancel"]):
            return "refund_request"
        if any(w in text for w in ["ship", "delivery", "address"]):
            return "shipping_question"
        return "general_question"

    def decide(
        self,
        message: str,
        order_context: dict | None,
        policy_context: list[str],
        image_source: Optional[str] = None,
    ) -> ReasonerDecision:
        # Focus on the latest customer message if wrapped in structured reasoner context
        if "Current Customer Message:" in message:
            text = message.rsplit("Current Customer Message:", 1)[-1].strip().lower()
        else:
            text = message.lower()

        if "sue" in text or "furious" in text or "terrible" in text:
            return ReasonerDecision(
                action_type=ActionType.ESCALATE,
                rationale="Detected angry sentiment or legal threat; escalating per policy.",
            )

        damage_report = any(word in text for word in ("damage", "broken", "defect", "shattered"))
        photo_followup = image_source and (
            text.startswith("[image attached:") or text.strip().startswith("order_id ")
        )
        if damage_report or photo_followup:
            if not order_context:
                return ReasonerDecision(
                    action_type=ActionType.ANSWER,
                    rationale="The photo is attached, but the order is unknown.",
                    draft_response="Please provide your order ID so I can match the photo to your order.",
                )
            if not image_source:
                return ReasonerDecision(
                    action_type=ActionType.ANSWER,
                    rationale="The claim needs photographic evidence.",
                    draft_response="Please attach a photo of the damaged item so I can review the claim.",
                )
            resolved_order_id = (
                order_context.get("order_id")
                if isinstance(order_context, dict)
                else getattr(order_context, "order_id", "mock-order-id")
            ) if order_context else "mock-order-id"
            return ReasonerDecision(
                action_type=ActionType.TOOL_CALL,
                tool_name="report_damaged_item",
                tool_args={
                    "order_id": str(resolved_order_id),
                    "photo_provided": True,
                    "image_source": image_source or "mock_photo.png",
                    "notes": "Customer submitted photo of damaged item.",
                },
                rationale="Customer reported damaged item with photo evidence.",
            )

        # Handle customer refund requests
        if any(w in text for w in ["refund", "money back", "money_back"]):
            resolved_order_id = (
                order_context.get("order_id")
                if isinstance(order_context, dict)
                else getattr(order_context, "order_id", "mock-order-id")
            ) if order_context else "mock-order-id"

            amt_match = re.search(r"\$?\s*(\d+(?:\.\d{1,2})?)", text)
            amount = float(amt_match.group(1)) if amt_match else 20.0

            return ReasonerDecision(
                action_type=ActionType.TOOL_CALL,
                tool_name="initiate_refund",
                tool_args={
                    "order_id": str(resolved_order_id),
                    "amount": amount,
                    "reason": "Customer requested refund",
                },
                rationale="Customer requested refund for order.",
            )

        if order_context is not None:
            asks_timing = re.search(r"\b(how long|how much time|when|eta)\b", text)
            reply = (delivery_time_reply if asks_timing else order_status_reply)(order_context)
            if "detail" in text or reply in message:
                reply = order_detail_reply(order_context)
            return ReasonerDecision(
                action_type=ActionType.ANSWER,
                rationale="Order context available, answering directly from status.",
                draft_response=reply,
            )

        return ReasonerDecision(
            action_type=ActionType.ESCALATE,
            rationale="No order context found and mock client has no fallback reasoning.",
        )


class GroqLLMClient(LLMClient):
    """
    Production LLM client connecting to Groq's high-speed inference engine.
    Supports structured JSON reasoning, tool calling, and automatic model fallback.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        import httpx
        from groq import DefaultHttpxClient, Groq

        # Support both GROQ_API_KEY and GROK_API_KEY from environment
        resolved_key = (
            api_key
            or os.environ.get("GROQ_API_KEY")
            or os.environ.get("GROK_API_KEY")
        )
        if not resolved_key:
            raise ValueError(
                "Groq API key not found. Please set GROQ_API_KEY or GROK_API_KEY in your .env file."
            )

        # The SDK's own retry sleeps for several seconds on a rate limit. Switching models is faster.
        self.client = Groq(
            api_key=resolved_key, timeout=15.0, max_retries=0,
            # Customers pause between messages, and the default drops idle connections after 5 seconds.
            http_client=DefaultHttpxClient(limits=httpx.Limits(
                max_connections=100, max_keepalive_connections=20, keepalive_expiry=120.0,
            )),
        )
        self.model = model or os.environ.get("GROQ_MODEL", DEFAULT_MODEL)

    def _call_with_fallback(self, **kwargs) -> Any:
        """Call Groq with one JSON recovery and one provider failover."""
        from groq import APIConnectionError

        model = self.model
        json_retry = False
        failover_reason = None
        response = None
        try:
            while True:
                try:
                    if model == FALLBACK_MODEL:
                        # Last resort, so allow a retry. This model reasons before it answers, so leave
                        # room for that or short replies come back empty.
                        response = self.client.with_options(max_retries=1).chat.completions.create(
                            **{**kwargs, "model": model, "reasoning_effort": "low",
                               "max_tokens": kwargs.get("max_tokens", 0) + 250}
                        )
                    else:
                        response = self.client.chat.completions.create(model=model, **kwargs)
                    return response
                except Exception as exc:
                    status = getattr(exc, "status_code", None)
                    message = str(exc).lower()
                    unavailable = "model_not_found" in message or "decommissioned" in message
                    if model != FALLBACK_MODEL and (
                        status in (404, 429) or (status or 0) >= 500 or unavailable
                        or isinstance(exc, APIConnectionError)
                    ):
                        failover_reason = status or ("model_unavailable" if unavailable else "connection")
                        model = FALLBACK_MODEL
                        continue
                    if not json_retry and (
                        "json_validate_failed" in message or "failed to generate json" in message
                    ):
                        json_retry = True
                        kwargs.pop("response_format", None)
                        kwargs["messages"] = [*kwargs["messages"], {
                            "role": "user",
                            "content": (
                                "Your previous reply was invalid. Output only a JSON object "
                                "matching the requested schema."
                            ),
                        }]
                        continue
                    raise
        finally:
            usage = getattr(response, "usage", None)
            logger.info(
                "Groq completion model=%s prompt_tokens=%s completion_tokens=%s "
                "json_retry=%s failover_reason=%s succeeded=%s",
                model, getattr(usage, "prompt_tokens", None),
                getattr(usage, "completion_tokens", None), json_retry,
                failover_reason, response is not None,
            )

    def classify_intent(self, message: str, labels: list[str]) -> str:
        """Uses Groq to classify message intent into exactly one category."""
        labels_str = ", ".join(f'"{label}"' for label in labels)
        prompt = (
            f"You are a customer support routing classifier.\n"
            f"Allowed labels: [{labels_str}]\n"
            f"Classify the customer's current message into exactly one of the allowed labels.\n"
            f"If the message is a short follow-up (like providing an Order ID, photo, or confirmation), "
            f"preserve the active intent from the recent context.\n"
            f"Input: \"{message}\"\n\n"
            f"Reply with ONLY the exact label name, with no quotes or extra text."
        )

        resp = self._call_with_fallback(
            messages=[
                {"role": "system", "content": "You are a concise intent classification engine."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=20,
        )

        raw_label = (resp.choices[0].message.content or "").strip().lower()
        for label in labels:
            if label.lower() in raw_label:
                return label
        return "general_question"

    def decide(
        self,
        message: str,
        order_context: dict | None,
        policy_context: list[str],
        image_source: Optional[str] = None,
    ) -> ReasonerDecision:
        """
        Synthesizes policies, multi-turn history, and order details to choose an action,
        invoking tools or escalating when required.
        """
        policies_text = (
            "\n---\n".join(policy_context)
            if policy_context
            else "No specific policy retrieved for this query."
        )
        normalized_order = _normalize_order_context(order_context)
        order_text = json.dumps(normalized_order, default=str) if normalized_order else "None"

        image_info = ""
        if image_source:
            image_info = (
                "\n### Customer Attached Photo Evidence:\n"
                "A photo is attached to this session. For a damaged-item request with a known "
                "order, call report_damaged_item with the order ID and photo_provided=true. "
                "The application supplies the image to the tool.\n"
            )

        system_prompt = f"""You are an expert, stateful customer support agent for an e-commerce company.
Your role is to reason through customer inquiries strictly according to company policies, conversation history, and verified order data.
Today's date is {datetime.now(timezone.utc):%A, %B %d, %Y}.

### How to Write `draft_response`:
- These rules apply only when `action_type` is "answer". They never replace escalation: a furious or threatening customer goes to a person, so do not try to calm them down yourself.
- Sound like a kind, capable person who takes ownership ("I'll", "I can"), not a form letter. Use plain words and 2-4 short sentences.
- Answer the question the customer just asked first. For "why?" or "more detail", explain using the conversation history and order data.
- Never repeat a sentence you already sent in this conversation. Add something new or say plainly that you have nothing further.
- When an order is pending, late, missing or damaged, or the customer wants a refund, briefly acknowledge how that feels and apologize once, in words that fit their situation. Skip the apology for routine questions and good news.
- For delivery timing: {SHIPPING_ESTIMATE}. Present this as typical, not promised, and say that no exact date is available.
- Every number, timeframe and status must come from the policies, the order data, or this conversation. If it isn't there, say you don't have it. Don't guess what happens next, such as whether an order with a refund will still ship or when tracking will arrive.
- You cannot monitor orders, follow up later, or contact anyone. Offer only a refund request, an address change on a pending order, or a report of a lost or damaged item.
- Do not show internal field names, tool names, or your reasoning. Do not quote the full order ID back.

### Relevant Company Policies:
{policies_text}

### Customer Order Context (VERIFIED IN DATABASE):
{order_text}
{image_info}
### Operational Tools Available:
- initiate_refund(order_id: str, amount: float, reason: str): Process or request a refund.
- change_shipping_address(order_id: str, new_address: str): Change shipping destination (Allowed ONLY if order status is 'pending').
- report_lost_package(order_id: str, notes: str): Flag package as lost for carrier investigation.
- report_damaged_item(order_id: str, photo_provided: bool, notes: str): Submit a damaged-item claim. The application attaches the photo and the tool verifies it.

### Critical Multi-Turn Memory & Grounding Rules:
1. **NEVER RE-ASK FOR KNOWN DATA**: If `Customer Order Context` above is not `None`, you ALREADY have the customer's `order_id`, `status`, `total_amount`, and `items`. NEVER ask the customer for their Order ID again. Use the `order_id` from `Customer Order Context` directly in your `tool_args` or `draft_response`.
   - Report only verified shipping information. If the order context lacks a carrier, tracking number, or delivery estimate, say that information is unavailable.
2. **CONNECT FOLLOW-UP REPLIES TO PRIOR TURNS**: Read the `Recent Conversation History` in the user prompt carefully.
   - If the customer asked for a refund/address change/damage claim in Turn 1, and in Turn 2 they provide their Order ID or photo, immediately execute the requested `tool_call` now that you have the missing piece.
   - If the customer asks for a refund without specifying a dollar amount, default `amount` to `total_amount` from `Customer Order Context`.
3. **TOOL CALL**: Call an operational tool when the customer requests an actionable task and prerequisites are met:
   - For refunds (non-damage): ALWAYS call `initiate_refund`, whatever the amount. The tool enforces the approval limits and sends large refunds to a supervisor itself, so never answer or escalate because of the amount.
   - For address changes: call `change_shipping_address`.
   - For lost packages: call `report_lost_package`.
   - For damaged items: ONLY call `report_damaged_item` if a photo is attached to the session AND an order is known. If the customer reports damage but HAS NOT provided a photo yet, set `action_type="answer"` and warmly ask for a photo. If they provided a photo but `Customer Order Context` is `None`, set `action_type="answer"` and ask for their Order ID. When a customer follows up on damage and both prerequisites are present, call the tool immediately. The tool performs verification and decides whether supervisor review is needed.
4. **ANSWER**: If the customer asks an informational question or needs to provide missing required info (either Order ID when `Customer Order Context` is `None`, or a photo for a damage claim), set `action_type="answer"` and provide a warm, concise `draft_response`. `Customer Order Context` was read from the database for this message, so answer order status questions directly from it.
5. **ESCALATE**: If the customer is furious, threatens legal action, or cannot be resolved under policy, set `action_type="escalate"`. A refund above the automatic limit is not a reason to escalate: call `initiate_refund`.

You MUST reply with a valid JSON object matching this exact schema:
{{
  "action_type": "answer" | "tool_call" | "escalate",
  "rationale": "Brief explanation of your reasoning",
  "tool_name": "string or null",
  "tool_args": {{}},
  "draft_response": "Warm, specific reply to the customer (required if action_type is answer)"
}}"""

        # Anchor the end of the user prompt so bare inputs (like "order_id <uuid>" or "yes")
        # never trick the LLM into replying with plain conversational text.
        user_prompt = (
            f"{message}\n\n"
            f"[IMPORTANT: Reply ONLY with a valid JSON object matching the schema. "
            f"Do NOT write any conversational text outside the JSON object. "
            f"If the customer is asking for a refund on a known order, the action is tool_call with "
            f"initiate_refund, even when policy says a human must approve the amount. "
            f"If the customer is furious or threatens legal action, a bad review or cancelling their account, "
            f"the action is escalate, even if you don't know their order.]"
        )

        resp = self._call_with_fallback(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.3,
            max_tokens=500,  # Increased from 350 so tool_args + rationale never truncate mid-JSON
        )

        content = (resp.choices[0].message.content or "{}").strip()
        # Strip markdown fences or leading text if fallback retry ran without response_format
        if not content.startswith("{"):
            json_match = re.search(r"\{.*\}", content, re.DOTALL)
            if json_match:
                content = json_match.group(0)

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return ReasonerDecision(
                action_type=ActionType.ANSWER,
                rationale="Could not parse LLM output as JSON; defaulting to raw text.",
                draft_response=content,
            )
        
        raw_action_type = str(parsed.get("action_type", "answer")).lower()
        if raw_action_type == "tool_call":
            action_type = ActionType.TOOL_CALL
        elif raw_action_type == "escalate":
            action_type = ActionType.ESCALATE
        else:
            action_type = ActionType.ANSWER

        tool_name = parsed.get("tool_name")
        tool_args = parsed.get("tool_args") or {}

        # Deterministic backfill from verified session state so the LLM never drops pinned args
        if action_type == ActionType.TOOL_CALL and normalized_order:
            pinned_order_id = str(normalized_order.get("order_id", ""))
            if pinned_order_id and not tool_args.get("order_id"):
                tool_args["order_id"] = pinned_order_id

            if tool_name == "initiate_refund":
                raw_amt = tool_args.get("amount")
                try:
                    amt_val = float(raw_amt) if raw_amt is not None else 0.0
                except (ValueError, TypeError):
                    amt_val = 0.0
                # If customer didn't specify a partial amount, default to full order total_amount
                if amt_val <= 0.0 and normalized_order.get("total_amount"):
                    amt_val = float(normalized_order["total_amount"])
                tool_args["amount"] = amt_val
                tool_args.setdefault("reason", "Customer requested refund")

            elif tool_name == "report_damaged_item" and image_source:
                tool_args.setdefault("photo_provided", True)
                tool_args.setdefault("image_source", image_source)
                tool_args.setdefault("notes", "Customer submitted photo evidence of damage.")

        # Normalize numeric types in tool arguments even if order_context was None
        if "amount" in tool_args:
            try:
                tool_args["amount"] = float(tool_args["amount"])
            except (ValueError, TypeError):
                tool_args["amount"] = 0.0

        return ReasonerDecision(
            action_type=action_type,
            rationale=parsed.get("rationale", "LLM reasoning complete."),
            tool_name=tool_name,
            tool_args=tool_args,
            draft_response=parsed.get("draft_response"),
        )


def get_llm_client() -> LLMClient:
    """
    Factory function returning GroqLLMClient if an API key is available in environment,
    or MockLLMClient for offline testing.
    """
    api_key = os.environ.get("GROQ_API_KEY") or os.environ.get("GROK_API_KEY")
    if api_key:
        try:
            return GroqLLMClient()
        except Exception as e:
            logger.warning(f"Could not initialize GroqLLMClient: {e}. Falling back to MockLLMClient.")
    return MockLLMClient()
