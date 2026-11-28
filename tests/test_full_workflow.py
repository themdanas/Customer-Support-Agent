from __future__ import annotations
import os
import uuid
import pytest
import psycopg2
import psycopg2.extras
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver

from src.agent.llm_client import LLMClient
from src.agent.state import ActionType, ReasonerDecision, ConversationStatus
from src.agent.graph import build_graph
from src.agent.persistence import get_checkpointer, get_thread_config
from src.agent.human_approval import resume_approval
from src.agent.tools.customer_tools import create_support_ticket


class ScriptedLLMClient(LLMClient):
    """
    Test LLM that responds according to a programmed sequence of decisions.
    """
    def __init__(self, intent: str, decision: ReasonerDecision):
        self._intent = intent
        self._decision = decision

    def classify_intent(self, message: str, labels: list[str]) -> str:
        return self._intent

    def decide(self, message: str, order_context: dict | None, policy_context: list[str]) -> ReasonerDecision:
        return self._decision


@pytest.fixture
def db_conn():
    db_url = os.environ.get(
        "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/support_agent"
    )
    conn = psycopg2.connect(db_url)
    yield conn
    conn.close()


def setup_customer_and_order(conn, status="delivered", amount=100.0) -> tuple[str, str]:
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cur.execute(
        "INSERT INTO customers (full_name, email) VALUES (%s, %s) RETURNING customer_id",
        (f"Journey User {uuid.uuid4()}", f"journey-{uuid.uuid4()}@example.com"),
    )
    cust_id = str(cur.fetchone()["customer_id"])
    cur.execute(
        """
        INSERT INTO orders (customer_id, status, total_amount)
        VALUES (%s, %s::order_status, %s)
        RETURNING order_id
        """,
        (cust_id, status, amount),
    )
    order_id = str(cur.fetchone()["order_id"])
    conn.commit()
    return cust_id, order_id


def test_e2e_journey_order_status_success(db_conn):
    cust_id, order_id = setup_customer_and_order(db_conn, status="shipped")
    decision = ReasonerDecision(
        action_type=ActionType.ANSWER,
        rationale="Order found",
        draft_response=f"Your order {order_id} is currently shipped.",
    )
    llm = ScriptedLLMClient(intent="order_status", decision=decision)
    app = build_graph(llm, checkpointer=MemorySaver())

    thread_id = str(uuid.uuid4())
    config = get_thread_config(thread_id)

    state = {
        "conversation_id": thread_id,
        "customer_id": cust_id,
        "messages": [{"role": "user", "content": f"Where is my order {order_id}?"}],
    }

    result = app.invoke(state, config=config)

    assert result["intent"] == "order_status"
    assert result["status"] == ConversationStatus.RESOLVED
    assert f"Your order {order_id} is currently shipped." in result["final_response"]
    assert result["order_context"]["status"] == "shipped"


def test_e2e_journey_address_change_on_shipped_order_rejected_by_policy(db_conn):
    cust_id, order_id = setup_customer_and_order(db_conn, status="shipped")
    decision = ReasonerDecision(
        action_type=ActionType.TOOL_CALL,
        rationale="Customer requested address change",
        tool_name="change_shipping_address",
        tool_args={"order_id": order_id, "new_address": "123 Ocean Drive, Miami, FL"},
    )
    llm = ScriptedLLMClient(intent="shipping_question", decision=decision)
    app = build_graph(llm, checkpointer=MemorySaver())

    thread_id = str(uuid.uuid4())
    config = get_thread_config(thread_id)

    state = {
        "conversation_id": thread_id,
        "customer_id": cust_id,
        "messages": [
            {
                "role": "user",
                "content": f"Can I change the delivery address for order {order_id} to 123 Ocean Drive?",
            }
        ],
    }

    result = app.invoke(state, config=config)

    assert result["status"] == ConversationStatus.RESOLVED
    assert result["action_result"].success is False
    assert "refuse delivery" in result["final_response"]


def test_e2e_journey_repeat_contacts_detected_in_retrieval(db_conn):
    cust_id, order_id = setup_customer_and_order(db_conn, status="delivered")
    # Log 2 prior tickets
    create_support_ticket(cust_id, subject="Where is it?", order_id=order_id)
    create_support_ticket(cust_id, subject="Still not delivered", order_id=order_id)

    decision = ReasonerDecision(
        action_type=ActionType.ANSWER,
        rationale="Checking status",
        draft_response="Looking into your account.",
    )
    llm = ScriptedLLMClient(intent="order_status", decision=decision)
    app = build_graph(llm, checkpointer=MemorySaver())

    thread_id = str(uuid.uuid4())
    config = get_thread_config(thread_id)

    state = {
        "conversation_id": thread_id,
        "customer_id": cust_id,
        "messages": [{"role": "user", "content": f"Check order {order_id}"}],
    }

    result = app.invoke(state, config=config)

    # Retrieval should have enriched ticket_count = 2
    assert result["ticket_count"] == 2


def test_e2e_journey_damaged_item_multi_turn_with_photo_submission(db_conn, tmp_path, monkeypatch):
    from src.agent.tools import vision_tools
    monkeypatch.setattr(
        vision_tools,
        "inspect_damage_photo",
        lambda img, product_name=None, api_key=None: {
            "verified": True,
            "has_damage": True,
            "confidence": 0.98,
            "damage_description": "Severe crack across screen",
            "summary": "Physical damage confirmed",
        },
    )

    cust_id, order_id = setup_customer_and_order(db_conn, status="delivered")
    img_file = tmp_path / "broken_phone.jpg"
    img_file.write_bytes(b"\xff\xd8\xffdummyjpg")

    class MultiTurnDamagedLLM(LLMClient):
        def classify_intent(self, message: str, labels: list[str]) -> str:
            return "refund_request"

        def decide(self, message: str, order_context: dict | None, policy_context: list[str], image_source: str | None = None) -> ReasonerDecision:
            if image_source or "image attached" in message.lower():
                resolved_id = order_context.get("order_id") if order_context else order_id
                return ReasonerDecision(
                    action_type=ActionType.TOOL_CALL,
                    tool_name="report_damaged_item",
                    tool_args={
                        "order_id": str(resolved_id),
                        "photo_provided": True,
                        "image_source": image_source or str(img_file),
                    },
                    rationale="Customer submitted photo of damaged goods.",
                )
            return ReasonerDecision(
                action_type=ActionType.ANSWER,
                rationale="Asking for photo evidence",
                draft_response="Please provide photographic evidence of the damaged or defective item.",
            )

    llm = MultiTurnDamagedLLM()
    app = build_graph(llm, checkpointer=MemorySaver())

    thread_id = str(uuid.uuid4())
    config = get_thread_config(thread_id)

    # Turn 1: Customer reports damage without photo
    turn1_state = {
        "conversation_id": thread_id,
        "customer_id": cust_id,
        "messages": [{"role": "user", "content": f"My item for order {order_id} arrived completely smashed."}],
    }
    turn1_result = app.invoke(turn1_state, config=config)
    assert "photographic evidence" in turn1_result["final_response"].lower()

    # Turn 2: Customer submits image via /image input
    turn2_messages = list(turn1_result["messages"])
    turn2_messages.append({
        "role": "user",
        "content": f"[Image attached: {img_file}] Here is the photo of the broken item.",
        "image_source": str(img_file),
    })
    turn2_state = {
        "conversation_id": thread_id,
        "customer_id": cust_id,
        "messages": turn2_messages,
        "image_source": str(img_file),
    }

    turn2_result = app.invoke(turn2_state, config=config)

    # Retrieval should have retained the order_context across turns
    assert turn2_result.get("order_context") is not None
    assert str(turn2_result["order_context"]["order_id"]) == order_id

    # Damaged claim authorized!
    assert turn2_result["status"] == ConversationStatus.RESOLVED
    assert "replacement or refund authorized" in turn2_result["final_response"].lower()


@pytest.mark.parametrize("persistent", [False, True])
def test_e2e_journey_multi_turn_refund_preserves_order_context(db_conn, persistent):
    """
    Test multi-turn context retention across conversation turns:
    - Turn 1: User asks about an order with an Order ID -> Agent responds with status.
    - Turn 2: User asks "Can I get a refund of $20 for it?" (NO Order ID in Turn 2 message)
              -> Agent remembers order_context from Turn 1, classifies intent as refund_request,
                 and processes the refund without re-asking for the Order ID.
    """
    from src.agent.llm_client import MockLLMClient

    cust_id, order_id = setup_customer_and_order(db_conn, status="delivered", amount=100.0)

    llm = MockLLMClient()
    checkpointer = get_checkpointer(use_postgres=True, force_refresh=True) if persistent else MemorySaver()
    if persistent:
        assert isinstance(checkpointer, PostgresSaver)
    app = build_graph(llm, checkpointer=checkpointer)

    thread_id = str(uuid.uuid4())
    config = get_thread_config(thread_id)

    # Turn 1: User provides Order ID and checks status
    turn1_state = {
        "conversation_id": thread_id,
        "customer_id": cust_id,
        "messages": [{"role": "user", "content": f"Where is my order {order_id}?"}],
    }
    turn1_result = app.invoke(turn1_state, config=config)

    assert turn1_result["intent"] == "order_status"
    assert turn1_result["order_context"] is not None
    assert str(turn1_result["order_context"]["order_id"]) == order_id
    assert "delivered" in turn1_result["final_response"].lower()

    # Turn 2 sends only the new message and relies on the checkpoint.
    follow_up = {"role": "user", "content": "Can I get a refund of $20 for it?"}
    turn2_state = {
        "messages": [follow_up],
    }

    turn2_result = build_graph(llm, checkpointer=checkpointer).invoke(turn2_state, config=config)

    # Context retention assertions
    assert turn2_result["intent"] == "refund_request"
    assert turn2_result.get("order_context") is not None
    assert str(turn2_result["order_context"]["order_id"]) == order_id
    assert turn2_result["messages"][:-1] == [*turn1_result["messages"], follow_up]

    # Financial guardrails & auto-approval assertions
    assert turn2_result["status"] == ConversationStatus.RESOLVED
    assert "refund" in turn2_result["final_response"].lower()
    assert "approved" in turn2_result["final_response"].lower()
    assert "$20.00" in turn2_result["final_response"]


def test_failed_order_switch_clears_checkpointed_order_and_photo(db_conn):
    from src.agent.llm_client import MockLLMClient

    customer_id, owned_order_id = setup_customer_and_order(db_conn, status="shipped")
    _, other_order_id = setup_customer_and_order(db_conn)
    app = build_graph(MockLLMClient(), checkpointer=MemorySaver())
    config = get_thread_config(str(uuid.uuid4()))
    first = app.invoke(
        {
            "customer_id": customer_id,
            "messages": [{
                "role": "user",
                "content": f"Check order {owned_order_id}",
                "image_source": "old-photo.jpg",
            }],
        },
        config=config,
    )
    assert first["order_context"]["order_id"] == owned_order_id
    assert first["image_source"] == "old-photo.jpg"

    switched = app.invoke(
        {"messages": [{"role": "user", "content": f"Check order {other_order_id}"}]},
        config=config,
    )
    assert switched["order_context"] is None
    assert switched["image_source"] is None
    assert switched["ticket_count"] == 0
    assert "shipped" not in switched["final_response"]

    follow_up = app.invoke(
        {"messages": [{"role": "user", "content": "Please refund $20 for it."}]},
        config=config,
    )
    assert follow_up["order_context"] is None
    assert follow_up["image_source"] is None
    assert follow_up["action_result"] is None
    assert "couldn't verify" in follow_up["final_response"]
    with db_conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM refunds WHERE order_id IN (%s, %s)", (owned_order_id, other_order_id))
        assert cur.fetchone()[0] == 0


def test_order_tool_rejects_model_target_outside_verified_order(db_conn):
    customer_id, owned_order_id = setup_customer_and_order(db_conn)
    _, other_order_id = setup_customer_and_order(db_conn)
    llm = ScriptedLLMClient("refund_request", ReasonerDecision(
        action_type=ActionType.TOOL_CALL,
        rationale="Refund request",
        tool_name="initiate_refund",
        tool_args={"order_id": other_order_id, "amount": 20},
    ))
    result = build_graph(llm, checkpointer=MemorySaver()).invoke(
        {
            "customer_id": customer_id,
            "messages": [{"role": "user", "content": f"Refund order {owned_order_id}"}],
        },
        config=get_thread_config(str(uuid.uuid4())),
    )
    assert result["order_context"]["order_id"] == owned_order_id
    assert not result["action_result"].success
    with db_conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM refunds WHERE order_id IN (%s, %s)", (owned_order_id, other_order_id))
        assert cur.fetchone()[0] == 0

