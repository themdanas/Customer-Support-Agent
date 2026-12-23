"""Customer and supervisor HTTP service for the support graph."""
from __future__ import annotations

import base64
import hmac
import json
import logging
import os
from contextlib import contextmanager
from io import BytesIO
from threading import Lock
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Path, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError
from starlette.datastructures import UploadFile

from src.agent.graph import build_graph
from src.agent.human_approval import resume_approval
from src.agent.llm_client import get_llm_client
from src.agent.persistence import get_connection_pool, get_lock_pool, get_thread_config
from src.agent.replies import pending_review_reply
from src.agent.retrieval import order_belongs_to_customer
from src.agent.state import ConversationStatus, OrderStatus

logger = logging.getLogger(__name__)
MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_IMAGE_PIXELS = 12_000_000
IMAGE_TYPES = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}

Message = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class ChatInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conversation_id: UUID | None = None
    message: Message


class ReviewInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    case_id: UUID
    approved: bool
    notes: Annotated[str, StringConstraints(max_length=2000)] = ""


class PublicOrder(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra="ignore")
    order_id: str
    status: OrderStatus
    total_amount: float


class PublicTrace(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra="ignore")
    node_name: Literal["router", "retrieval", "reasoner", "action", "human_approval", "response_builder"]
    latency_ms: float


class ChatOutput(BaseModel):
    conversation_id: UUID
    final_response: str
    status: ConversationStatus
    order_context: PublicOrder | None = None
    trace: list[PublicTrace]
    case_id: UUID | None = None


def _credentials(name: str, *, customers: bool = False) -> dict[str, bytes]:
    raw = json.loads(os.getenv(name) or "{}")
    if not isinstance(raw, dict) or any(
        not identity.strip() or not isinstance(key, str) or not key.strip()
        for identity, key in raw.items()
    ):
        raise ValueError(f"{name} must map identities to non-empty API keys")
    result = {
        str(UUID(identity)) if customers else identity: key.encode("utf-8")
        for identity, key in raw.items()
    }
    if len(result) != len(raw):
        raise ValueError(f"{name} contains duplicate identities")
    return result


async def _read_body(request: Request, limit: int) -> bytes:
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise HTTPException(413, "Request exceeds the upload limit.")
        data.extend(chunk)
    return bytes(data)


def _validated_image(data: bytes, content_type: str | None) -> str:
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image exceeds 4 MiB.")
    image_format = IMAGE_TYPES.get(content_type or "")
    if not image_format:
        raise HTTPException(415, "Upload a JPEG, PNG, or WebP image.")
    try:
        with Image.open(BytesIO(data), formats=[image_format]) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(413, "Image exceeds 12 megapixels.")
            if getattr(image, "is_animated", False):
                raise HTTPException(415, "Upload a still image.")
            # Re-encode pixels only, dropping filename, metadata, and trailing bytes.
            with image.convert("RGB") as pixels:
                pixels.info.clear()
                output = BytesIO()
                pixels.save(output, format=image_format)
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image exceeds 12 megapixels.") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(422, "Image could not be decoded.") from exc
    if output.tell() > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Decoded image exceeds 4 MiB after normalization.")
    return f"data:{content_type};base64,{base64.b64encode(output.getvalue()).decode('ascii')}"


async def _chat_input(request: Request) -> tuple[ChatInput, str | None]:
    media = request.headers.get("content-type", "").partition(";")[0].lower()
    if media == "application/json":
        body = await _read_body(request, 32 * 1024)
        try:
            return ChatInput.model_validate_json(body), None
        except ValidationError as exc:
            raise HTTPException(422, "Provide a message and optional conversation UUID.") from exc
    if media != "multipart/form-data":
        raise HTTPException(415, "Use JSON or multipart form data.")
    body = await _read_body(request, MAX_IMAGE_BYTES + 32 * 1024)

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    bounded_request = Request(request.scope, receive=receive)
    async with bounded_request.form(max_files=1, max_fields=2, max_part_size=16 * 1024) as form:
        fields = dict(form)
        if len(fields) != len(form.multi_items()):
            raise HTTPException(422, "Use one value per field.")
        upload = fields.pop("image", None)
        if upload is not None and not isinstance(upload, UploadFile):
            raise HTTPException(422, "The image field must be a file upload.")
        try:
            payload = ChatInput.model_validate(fields)
        except ValidationError as exc:
            raise HTTPException(422, "Provide a message and optional conversation UUID.") from exc
        image = None
        if upload is not None:
            data = await upload.read(MAX_IMAGE_BYTES + 1)
            image = await run_in_threadpool(_validated_image, data, upload.content_type)
        return payload, image


def _public_state(conversation_id: UUID, state: dict, *, customer_id: str, interrupts=()) -> ChatOutput:
    order = state.get("order_context")
    case_id = interrupts[0].value.get("case_id") if interrupts else state.get("approval_case_id")
    trace = []
    for step in reversed(state.get("trace") or []):
        entry = PublicTrace.model_validate(step)
        trace.append(entry)
        if entry.node_name == "router":
            break
    return ChatOutput(
        conversation_id=conversation_id,
        final_response=pending_review_reply(state) if interrupts else (
            state.get("final_response") or "Your request is still being processed."
        ),
        status=ConversationStatus.PENDING_APPROVAL if interrupts else state.get(
            "status", ConversationStatus.IN_PROGRESS
        ),
        order_context=PublicOrder.model_validate(order)
        if order_belongs_to_customer(order, customer_id) else None,
        trace=list(reversed(trace)),
        case_id=case_id,
    )


@contextmanager
def _thread_lock(conversation_id: UUID | str):
    # Use a separate pool so requests holding a lock cannot exhaust the graph's pool.
    with get_lock_pool().connection(timeout=5) as conn:
        locked, = conn.execute(
            "SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 3))", (str(conversation_id),)
        ).fetchone()
        if not locked:
            raise HTTPException(409, "A request is already running for this conversation.")
        yield


def create_app() -> FastAPI:
    customers = _credentials("SUPPORT_AGENT_CUSTOMER_KEYS", customers=True)
    supervisors = _credentials("SUPPORT_AGENT_SUPERVISOR_KEYS")
    keys = [*customers.values(), *supervisors.values()]
    if len(keys) != len(set(keys)):
        raise ValueError("Each API identity must have a distinct key")

    service = FastAPI(title="Support Agent")
    origin = os.getenv("SUPPORT_AGENT_DEMO_ORIGIN")
    if origin:
        parsed = urlsplit(origin)
        if (
            parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username or parsed.path or parsed.query or parsed.fragment
        ):
            raise ValueError("SUPPORT_AGENT_DEMO_ORIGIN must be a single HTTP origin")
        service.add_middleware(
            CORSMiddleware, allow_origins=[origin], allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-API-Key"],
        )

    graph = None
    graph_lock = Lock()

    def workflow():
        nonlocal graph
        with graph_lock:
            if graph is None:
                from langgraph.checkpoint.postgres import PostgresSaver
                from src.agent.persistence import get_checkpointer

                checkpointer = get_checkpointer(use_postgres=True)
                if not isinstance(checkpointer, PostgresSaver):
                    raise HTTPException(503, "Support service is unavailable.")
                graph = build_graph(get_llm_client(), checkpointer)
            return graph

    def authenticate(entries: dict[str, bytes]):
        def dependency(x_api_key: Annotated[str | None, Header()] = None) -> str:
            if x_api_key:
                supplied = x_api_key.encode("utf-8")
                for identity, key in entries.items():
                    if hmac.compare_digest(key, supplied):
                        return identity
            raise HTTPException(401, "Invalid API credentials.")
        return dependency

    customer = authenticate(customers)
    supervisor = authenticate(supervisors)

    @service.exception_handler(Exception)
    async def internal_error(request: Request, exc: Exception):
        from fastapi.responses import JSONResponse

        logger.error("API request failed (%s)", type(exc).__name__)
        return JSONResponse({"detail": "Support service is unavailable."}, status_code=503)

    @service.get("/health")
    def health():
        with get_connection_pool().connection(timeout=2) as conn:
            conn.execute("SELECT 1").fetchone()
        return {"status": "ok"}

    def customer_turn(payload: ChatInput, image: str | None, customer_id: str):
        conversation_id = payload.conversation_id or uuid4()
        # First-use checkpoint setup can create indexes concurrently.
        app = workflow()
        with _thread_lock(conversation_id):
            config = {**get_thread_config(str(conversation_id)), "recursion_limit": 25}
            snapshot = app.get_state(config)
            if snapshot.values and snapshot.values.get("customer_id") != customer_id:
                raise HTTPException(404, "Conversation not found.")
            if snapshot.interrupts:
                return _public_state(conversation_id, snapshot.values, customer_id=customer_id, interrupts=snapshot.interrupts)

            state = {
                "conversation_id": str(conversation_id),
                "customer_id": customer_id,
                "public_api": True,
                "messages": [{"role": "user", "content": payload.message}],
            }
            if image is not None:
                state["image_source"] = image
                state["messages"][0]["image_source"] = image
            # Save one checkpoint when the turn ends or pauses, not one per node. An interrupted
            # turn is never resumed midway: the customer's next message starts from the router.
            result = app.invoke(state, config=config, durability="exit")
            return _public_state(conversation_id, result, customer_id=customer_id, interrupts=result.get("__interrupt__") or ())

    @service.post("/api/v1/chat", response_model=ChatOutput)
    async def chat(request: Request, customer_id: str = Depends(customer)):
        payload, image = await _chat_input(request)
        return await run_in_threadpool(customer_turn, payload, image, customer_id)

    @service.get("/api/v1/chat/{conversation_id}", response_model=ChatOutput)
    def chat_status(conversation_id: UUID, customer_id: str = Depends(customer)):
        snapshot = workflow().get_state(get_thread_config(str(conversation_id)))
        if snapshot.values.get("customer_id") != customer_id:
            raise HTTPException(404, "Conversation not found.")
        return _public_state(conversation_id, snapshot.values, customer_id=customer_id, interrupts=snapshot.interrupts)

    @service.get("/api/v1/escalations")
    def escalations(_: str = Depends(supervisor)):
        with get_connection_pool().connection(timeout=2) as conn:
            rows = conn.execute(
                """
                SELECT e.escalation_id, e.conversation_id, e.reason, t.order_id, e.created_at
                FROM escalations e LEFT JOIN support_tickets t USING (ticket_id)
                WHERE e.reviewed_at IS NULL AND e.conversation_id IS NOT NULL
                ORDER BY e.created_at, e.escalation_id
                """
            ).fetchall()
        return [
            {"case_id": case, "conversation_id": thread, "reason": reason, "order_id": order, "created_at": created}
            for case, thread, reason, order, created in rows
        ]

    def review_case(conversation_id: str, review: ReviewInput, reviewer: str):
        app = workflow()
        with _thread_lock(conversation_id):
            with get_connection_pool().connection(timeout=2) as conn:
                case = conn.execute(
                    """
                    SELECT approved FROM escalations
                    WHERE conversation_id = %s AND escalation_id = %s
                    """,
                    (conversation_id, review.case_id),
                ).fetchone()
            if case is None:
                raise HTTPException(404, "Review case not found.")
            snapshot = app.get_state(get_thread_config(conversation_id))
            pending = any(
                interrupt.value.get("case_id") == str(review.case_id)
                for interrupt in snapshot.interrupts
            )
            finishing = snapshot.next and snapshot.values.get("approval_case_id") == str(review.case_id)
            if case[0] is None or pending or finishing:
                if not pending and not finishing:
                    raise HTTPException(409, "The case is not ready for review.")
                result = resume_approval(
                    app, conversation_id, review.approved, reviewer, review.notes, case_id=str(review.case_id)
                )
                approved = result["approval_decision"]
                approved = approved["approved"] if isinstance(approved, dict) else approved.approved
            else:
                approved = case[0]
            return {"conversation_id": conversation_id, "case_id": review.case_id, "approved": approved, "status": "resolved"}

    @service.post("/api/v1/escalations/{conversation_id}/resolve")
    async def resolve(
        conversation_id: Annotated[str, Path(pattern=r"^[a-zA-Z0-9-]{1,128}$")],
        request: Request,
        reviewer: str = Depends(supervisor),
    ):
        body = await _read_body(request, 16 * 1024)
        try:
            review = ReviewInput.model_validate_json(body)
        except ValidationError as exc:
            raise HTTPException(422, "Provide a case UUID, an approval decision, and optional notes.") from exc
        return await run_in_threadpool(review_case, str(conversation_id), review, reviewer)

    return service


app = create_app()
