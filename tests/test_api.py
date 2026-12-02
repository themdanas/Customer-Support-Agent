from __future__ import annotations

import json
import os
from io import BytesIO
from uuid import uuid4

import psycopg2
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.agent.llm_client import MockLLMClient
from src.api import MAX_IMAGE_BYTES, create_app

CUSTOMER = {"X-API-Key": "customer-demo-key"}
OTHER = {"X-API-Key": "another-customer-key"}
SUPERVISOR = {"X-API-Key": "supervisor-demo-key"}


@pytest.fixture
def service(monkeypatch):
    url = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/support_agent")
    conn = psycopg2.connect(url)
    with conn, conn.cursor() as cursor:
        customers = []
        for _ in range(2):
            cursor.execute(
                "INSERT INTO customers (full_name, email) VALUES ('Test Customer', %s) RETURNING customer_id::text",
                (f"{uuid4()}@example.test",),
            )
            customers.append(cursor.fetchone()[0])
        cursor.execute(
            """
            INSERT INTO orders (customer_id, status, total_amount, placed_at, delivered_at)
            VALUES (%s, 'delivered', 100, now() - interval '1 day', now())
            RETURNING order_id::text
            """,
            (customers[0],),
        )
        order, = cursor.fetchone()
    monkeypatch.setenv("SUPPORT_AGENT_CUSTOMER_KEYS", json.dumps({
        customers[0]: CUSTOMER["X-API-Key"],
        customers[1]: OTHER["X-API-Key"],
    }))
    monkeypatch.setenv("SUPPORT_AGENT_SUPERVISOR_KEYS", json.dumps({"demo-reviewer": SUPERVISOR["X-API-Key"]}))
    monkeypatch.setenv("SUPPORT_AGENT_DEMO_ORIGIN", "https://demo.example.test")
    monkeypatch.setattr("src.api.get_llm_client", MockLLMClient)
    try:
        with TestClient(create_app(), raise_server_exceptions=False) as client:
            yield client, conn, order
    finally:
        conn.close()


def test_chat_continues_for_the_authenticated_customer(service):
    client, _, order = service
    url = "/api/v1/chat"
    first = client.post(url, headers=CUSTOMER, json={"message": f"What's the status of order {order}?"})
    assert first.status_code == 200
    state = first.json()
    assert state["order_context"] == {"order_id": order, "status": "delivered", "total_amount": 100}
    assert all(set(step) == {"node_name", "latency_ms"} for step in state["trace"])
    thread = state["conversation_id"]

    followup = {"conversation_id": thread, "message": "Where is it now?"}
    result = client.post(url, headers=CUSTOMER, json=followup)
    assert result.status_code == 200
    assert result.json()["order_context"]["order_id"] == order
    assert client.post(url, headers=OTHER, json=followup).status_code == 404
    assert client.get(f"{url}/{thread}", headers=OTHER).status_code == 404
    foreign = client.post(url, headers=OTHER, json={"message": f"Where is order {order}?"})
    assert foreign.status_code == 200
    assert foreign.json()["order_context"] is None
    assert client.post(url, json=followup).status_code == 401
    assert client.post(url, headers=SUPERVISOR, json=followup).status_code == 401
    assert client.post(url, headers=CUSTOMER, json={**followup, "customer_id": str(uuid4())}).status_code == 422


@pytest.mark.parametrize("approved", [True, False])
def test_supervisor_resolves_durable_case(service, approved):
    client, conn, order = service
    first = client.post("/api/v1/chat", headers=CUSTOMER, json={"message": f"Refund $90 for order {order}."})
    assert first.status_code == 200
    assert first.json()["status"] == "pending_approval"
    thread = first.json()["conversation_id"]

    queue = "/api/v1/escalations"
    assert client.get(queue, headers=CUSTOMER).status_code == 401
    cases = client.get(queue, headers=SUPERVISOR).json()
    case, = [case for case in cases if case["conversation_id"] == thread]
    assert case["order_id"] == order
    assert case["case_id"] == first.json()["case_id"]
    url = f"{queue}/{thread}/resolve"
    decision = {"case_id": case["case_id"], "approved": approved, "notes": "Internal supervisor notes"}
    assert client.post(url, headers=CUSTOMER, json=decision).status_code == 401
    assert client.post(url, headers=SUPERVISOR, json={**decision, "reviewer": "spoof"}).status_code == 422
    assert client.post(url, headers=SUPERVISOR, json={**decision, "case_id": str(uuid4())}).status_code == 404
    result = client.post(url, headers=SUPERVISOR, json=decision)
    assert result.status_code == 200
    assert result.json()["approved"] is approved

    retry = client.post(url, headers=SUPERVISOR, json={**decision, "approved": not approved})
    assert retry.json() == result.json()
    assert all(item["case_id"] != case["case_id"] for item in client.get(queue, headers=SUPERVISOR).json())
    status = client.get(f"/api/v1/chat/{thread}", headers=CUSTOMER).json()
    assert status["status"] == "resolved"
    assert "Internal supervisor notes" not in status["final_response"]
    with conn, conn.cursor() as cursor:
        cursor.execute(
            """
            SELECT e.reviewer, r.status
            FROM escalations e JOIN refunds r USING (refund_id)
            WHERE e.escalation_id = %s
            """,
            (case["case_id"],),
        )
        assert cursor.fetchone() == ("demo-reviewer", "approved" if approved else "rejected")


def test_only_validated_image_uploads_reach_vision(service, monkeypatch):
    client, _, order = service
    url = "/api/v1/chat"
    message = {"message": f"Order {order} arrived broken."}
    assert client.post(url, headers=CUSTOMER, json={**message, "image_source": "/tmp/private.png"}).status_code == 422
    invalid = client.post(url, headers=CUSTOMER, data=message, files={"image": ("fake.png", b"fake", "image/png")})
    assert invalid.status_code == 422
    unsupported = client.post(url, headers=CUSTOMER, data=message, files={"image": ("photo.svg", b"<svg/>", "image/svg+xml")})
    assert unsupported.status_code == 415
    oversized = client.post(url, headers=CUSTOMER, data=message, files={
        "image": ("photo.png", b"x" * (MAX_IMAGE_BYTES + 1), "image/png"),
    })
    assert oversized.status_code == 413

    image = BytesIO()
    Image.new("RGB", (4, 4)).save(image, format="PNG")
    for key in ("GROQ_API_KEY", "GROK_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    valid = client.post(url, headers=CUSTOMER, data=message, files={
        "image": ("photo.png", image.getvalue(), "image/png"),
    })
    assert valid.status_code == 200
    assert valid.json()["status"] == "pending_approval"
    assert "data:image" not in valid.text


def test_health_and_demo_origin(service, monkeypatch):
    client, _, _ = service
    assert client.get("/health").json() == {"status": "ok"}
    allowed = client.options("/api/v1/chat", headers={
        "Origin": "https://demo.example.test", "Access-Control-Request-Method": "POST",
    })
    assert allowed.headers["access-control-allow-origin"] == "https://demo.example.test"
    denied = client.options("/api/v1/chat", headers={
        "Origin": "https://other.example.test", "Access-Control-Request-Method": "POST",
    })
    assert "access-control-allow-origin" not in denied.headers

    def offline():
        raise RuntimeError("internal connection detail")

    monkeypatch.setattr("src.api.get_connection_pool", offline)
    unavailable = client.get("/health")
    assert unavailable.status_code == 503
    assert "internal connection detail" not in unavailable.text
