from datetime import datetime, timezone

import pytest

from src.agent.llm_client import MockLLMClient
from src.agent.reasoner import make_reasoner_node
from src.agent.replies import order_status_reply, pending_review_reply, reviewed_reply, tool_result_reply
from src.agent.response_builder import response_builder_node
from src.agent.state import ActionResult, ActionType, ApprovalDecision, OrderStatus, ReasonerDecision

ORDER = {
    "order_id": "a0000000-0000-4000-8000-000000000002", "status": "pending", "total_amount": 100,
    "placed_at": datetime(2026, 12, 20, tzinfo=timezone.utc), "delivered_at": None,
}


def result(tool, success=False, output="internal detail", **extra):
    return ActionResult(tool_name=tool, success=success, output=output, **extra)


@pytest.mark.parametrize("status", list(OrderStatus))
def test_every_order_status_has_a_reply(status):
    assert status.value in order_status_reply({**ORDER, "status": status})


def test_follow_ups_get_different_answers():
    reasoner = make_reasoner_node(MockLLMClient())
    messages, replies = [], []
    for text in ("Where is my order?", "why?", "how much time it will take to deliver my order", "plz give me more detail"):
        messages.append({"role": "user", "content": text})
        reply = reasoner({"messages": list(messages), "order_context": ORDER})["decision"].draft_response
        messages.append({"role": "assistant", "content": reply})
        replies.append(reply)
    assert "sorry" in replies[0]
    assert all(before != after for before, after in zip(replies, replies[1:]))
    assert "3–7 business days" in replies[2] and "December 20" in replies[2]
    assert "$100.00" in replies[3]


def test_failed_actions_explain_why():
    for status, progress in (("requested", "with a supervisor"), ("approved", "been approved")):
        output = f"A refund already exists for this order ($90.00, status: {status})."
        reply = tool_result_reply({"action_result": result("initiate_refund", output=output)})
        assert "already has a $90.00 refund" in reply and progress in reply
    shipped = tool_result_reply({
        "action_result": result("change_shipping_address"), "order_context": {**ORDER, "status": "shipped"},
    })
    assert "already shipped" in shipped


def test_public_replies_hide_internal_details():
    state = {
        "public_api": True, "messages": [], "order_context": ORDER,
        "decision": ReasonerDecision(action_type=ActionType.TOOL_CALL, rationale="x", tool_args={"amount": 20.0}),
        "action_result": result("initiate_refund", success=True, output="refund_id=secret"),
    }
    reply = response_builder_node(state)["final_response"]
    assert "$20.00 demo refund" in reply and "secret" not in reply
    state["action_result"] = result("initiate_refund", output="Error executing tool: secret")
    assert "secret" not in response_builder_node(state)["final_response"]
    state["approval_decision"] = ApprovalDecision(approved=False, reviewer="r", reason="secret")
    declined = response_builder_node(state)["final_response"]
    assert "wasn't able to approve" in declined and "secret" not in declined


def test_review_replies_name_the_request():
    state = {"action_result": result("initiate_refund", success=True, requires_escalation=True)}
    assert "refund" in pending_review_reply(state) and "supervisor" in pending_review_reply(state)
    assert "approved your refund" in reviewed_reply(state, True)
    assert "supervisor" in pending_review_reply({})


class CalmLLM(MockLLMClient):
    def decide(self, *args, **kwargs):
        return ReasonerDecision(action_type=ActionType.ANSWER, rationale="x", draft_response="ok")


@pytest.mark.parametrize("text, action", [
    ("I am going to sue your company!", ActionType.ESCALATE),
    ("You will hear from my lawyer", ActionType.ESCALATE),
    ("My name is Sue, where is my order?", ActionType.ANSWER),
])
def test_legal_threats_always_reach_a_person(text, action):
    state = make_reasoner_node(CalmLLM())({"messages": [{"role": "user", "content": text}]})
    assert state["decision"].action_type == action
