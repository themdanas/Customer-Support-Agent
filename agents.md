# AGENTS.md — AI Customer Support Agent (`support-agent`)

This document is the single source of truth for Codex and other coding agents working on `support-agent`. Read this completely before making any edits.

---

## 1. Project Overview & Tech Stack

`support-agent` is a stateful, observable, end-to-end e-commerce customer support automation platform. It separates **probabilistic reasoning** (intent routing, policy synthesis, empathetic drafting) from **deterministic business logic** (database state, financial thresholds, vision policy rules, and Human-in-the-Loop interrupts).

- **Language & Environment:** Python 3.11+ (`.bot_env` virtual environment)
- **Orchestration:** LangGraph (`StateGraph`, `PostgresSaver` with `MemorySaver` fallback)
- **Database:** PostgreSQL 16 (Docker Compose)
- **LLM & Vision:** Groq API (`qwen/qwen3.8-27b`, automatic failover to `openai/gpt-oss-20b`) + offline `MockLLMClient` for unit tests
- **Policy Grounding (RAG):** Local chunked vector store (`policy_index.pkl` built from `policies/*.md`)
- **Testing & Evals:** `pytest` (52+ unit, integration, and E2E tests) + multi-turn evaluation harness (`eval/run_evals.py`)

---

## 2. Core Architecture & Graph Topology

Do **not** alter the graph topology or node names unless explicitly instructed:

```mermaid
flowchart TD
    User([Customer Message / Image]) --> Router[Router Node<br/><i>Multi-Turn Sticky Intent + Artifact Reset</i>]
    Router --> Retrieval[Retrieval Node<br/><i>Fresh Postgres Order + Ticket Count + Policy RAG</i>]
    Retrieval --> Reasoner[Reasoner Node<br/><i>Pinned Memory + Transcript -> Structured JSON</i>]

    Reasoner --> Cond{ActionType?}
    Cond -->|answer| ResponseBuilder[Response Builder Node<br/><i>Final Reply + Append Assistant Msg</i>]
    Cond -->|escalate| Approval[Human Approval Node<br/><i>HITL Interrupt / Resume</i>]
    Cond -->|tool_call| Action[Action Node<br/><i>Tool Execution & Deterministic Guardrails</i>]

    Action -->|requires_escalation=True| Approval
    Action -->|direct outcome| ResponseBuilder
    Approval -->|Supervisor Resumes a/r| ResponseBuilder
    ResponseBuilder --> Output([Final Response & Execution Trace])
```

### Repository Map

```text
support-agent/
├── docker/
│   ├── init.sql                     # PostgreSQL schema & seed data
│   └── postgres.Dockerfile
├── data/
│   ├── schema.sql                   # Reference PostgreSQL DDL
│   └── generate_synthetic_data.py   # Mock orders & tickets generator
├── policies/
│   ├── refund_policy.md             # Refund & damaged item policies
│   └── shipping_policy.md           # Shipping, delivery & address change rules
├── eval/
│   └── run_evals.py                 # 6-scenario multi-turn eval harness -> eval_report.json
├── src/
│   ├── cli.py                       # Interactive debug CLI (image drag/drop + HITL simulation)
│   ├── api.py                       # [TO BUILD] FastAPI HTTP service layer
│   └── agent/
│       ├── state.py                 # Pydantic models & AgentState TypedDict with custom reducers
│       ├── graph.py                 # LangGraph StateGraph & conditional edges
│       ├── llm_client.py            # GroqLLMClient (JSON self-healing + 503 fallback) & MockLLMClient
│       ├── persistence.py           # PostgresSaver pool & checkpointer
│       ├── router.py                # Multi-turn sticky intent classification node
│       ├── retrieval.py             # Fresh DB order lookup, ticket count & Policy RAG node
│       ├── reasoner.py              # Multi-turn prompt builder & structured decision node
│       ├── action.py                # Tool dispatch & execution node
│       ├── human_approval.py        # HITL interrupt pause/resume (`resume_approval`)
│       ├── response_builder.py      # Final response formatting & assistant message persistence
│       ├── observability/
│       │   ├── logger.py            # `@with_logging` node tracing decorator
│       │   └── tracer.py            # Latency & trace collectors
│       └── tools/
│           ├── order_tools.py       # Refunds, address changes, damaged goods, UUID extraction
│           ├── customer_tools.py    # Customer profile & repeat contact counts
│           ├── vision_tools.py      # Multimodal damage photo inspection
│           └── policy_rag/
│               ├── vector_store.py  # Local vector store implementation
│               └── ingest_policies.py # Policy chunking & index builder
├── tests/                           # 52+ unit, integration, and E2E tests
├── docker-compose.yml               # PostgreSQL 16 container service
└── pyproject.toml                   # PEP 621 package specification
```

---

## 3. Three-Tier Context Memory Design

To prevent context loss and LLM hallucinations across multi-turn conversations, memory is split into three explicit tiers inside `AgentState` (`src/agent/state.py`):

| Tier | State Field(s) | Mechanism / Reducer | Purpose & Hallucination Prevention |
| :--- | :--- | :--- | :--- |
| **Tier 1: Pinned Entity Memory** | `order_context`, `customer_profile`, `ticket_count`, `image_source`, `conversation_id`, `customer_id` | `preserve_if_none` reducer | Survives follow-up turns that omit the Order ID or image. `retrieval_node` re-fetches `order_context` from PostgreSQL on every turn using the pinned `order_id` so post-action status changes (e.g., `delivered` -> `refunded`) are immediately reflected. |
| **Tier 2: Sliding Conversation Buffer** | `messages` | `append_messages` reducer (prefix-deduplicating, capped at 16 messages) | Preserves conversational flow without hitting Groq token limits or relying on lossy LLM text summarization. `response_builder` appends assistant replies so both sides of the chat persist in checkpoints. |
| **Tier 3: Episodic / Transactional DB** | PostgreSQL (`orders`, `tickets`, `refunds`, `execution_traces`) | Deterministic SQL queries via `order_tools.py` & `customer_tools.py` | Ground truth for order state, repeat-contact escalation (`>= 3` tickets), refund idempotency, and audit traces. |

### Per-Turn Working State Reset
Per-turn execution fields (`decision`, `action_result`, `escalation`, `approval_decision`, `final_response`) are explicitly reset to `None` at the entry of `router_node` on every new user turn so Turn 1's tool outputs or escalations never bleed into Turn 2.

---

## 4. Deterministic Guardrails & Policy Rules

All financial and operational rules are enforced in Python (`order_tools.py`, `action.py`, `vision_tools.py`) rather than relying solely on system prompts:

| Operation | Condition / Policy | Automated Behavior | Escalation / Rejection Behavior |
| :--- | :--- | :--- | :--- |
| **Refund** | `amount <= $75.00` AND `amount <= 80%` of `order.total_amount` | Auto-approved & recorded in PostgreSQL | Pauses graph (`PENDING_APPROVAL`) for human supervisor review |
| **Refund Idempotency** | Order already `refunded` or active refund exists | Blocks duplicate refund creation | Returns clear status message without double-charging |
| **Address Change** | `order.status == "pending"` | Updates shipping address in PostgreSQL | Prohibited if order is `shipped` or `delivered` |
| **Damaged Items** | Delivered within 14 days + photo attached (`image_source`) | Groq Vision verifies damage -> auto-authorizes refund/replacement | Escalates if `> 14` days old or damage unverified |
| **Lost Package** | Delivery delay / missing package reported | Creates carrier claim ticket | Escalates to human agent for carrier trace |
| **Repeat Contacts** | Order reaches `>= 3` support tickets | Flagged during `retrieval_node` | Routes directly to human escalation |
| **Order Ownership** | Authenticated `customer_id` check | Returns order if `order.customer_id == state["customer_id"]` | Rejects cross-customer order access |

---

## 5. LLM Reliability & Self-Healing (`src/agent/llm_client.py`)

- **Structured JSON Enforcement:** `GroqLLMClient.decide()` uses `response_format={"type": "json_object"}` with `max_tokens=500` and a strict JSON instruction anchor at the end of the `user` message so bare fragment inputs (e.g., `"order_id 0d3ecb4b-..."`) do not trigger plain-text chat completions.
- **HTTP 400 `json_validate_failed` Recovery:** `_call_with_fallback()` catches Groq's server-side JSON validation error, removes `response_format`, appends a corrective system error prompt, retries once, and extracts the `{...}` payload via regex.
- **HTTP 503 / 429 / Timeout Failover:** The Groq client is initialized with `timeout=15.0, max_retries=0` so a rate limit never sleeps before failover. On any `5xx`, `429` (rate limit), `404` (decommissioned), timeout, or connection error, `_call_with_fallback()` immediately fails over to `FALLBACK_MODEL` (`openai/gpt-oss-20b`), which gets one SDK retry.
- **Deterministic `tool_args` Backfill:** If the LLM selects `ActionType.TOOL_CALL` but omits `order_id`, `image_source`, or refund `amount`, `decide()` backfills them from the verified `order_context` and session state.

---

## 6. Non-Negotiable Coding & State Invariants

1. **Preserve Graph Topology & Public Interfaces:**
   - Do **not** rename nodes (`router`, `retrieval`, `reasoner`, `action`, `human_approval`, `response_builder`), Pydantic models in `src/agent/state.py`, or tool function signatures.
2. **State Reducers & Immutability (`src/agent/state.py`):**
   - `messages` uses `append_messages` (prefix-deduplicating, 16-message sliding window).
   - `order_context`, `customer_profile`, `ticket_count`, `image_source`, `conversation_id`, `customer_id` use `preserve_if_none`.
   - `trace` uses `append_trace` (prefix-deduplicating, capped at 50 entries).
   - **Never** mutate `state["messages"]` or `state["trace"]` in place.
3. **Dual Compatibility (Direct Node Unit Tests vs. LangGraph `app.invoke`):**
   - Unit tests in `tests/test_nodes.py` call nodes directly as Python functions. Ensure all nodes and `@with_logging` work cleanly both in direct calls and inside compiled LangGraph execution.
   - Always handle both Pydantic model instances and plain `dict`s when reading `order_context`, `decision`, `action_result`, and `approval_decision` (because checkpointer deserialization may yield either).
4. **Deterministic Guardrails Stay in Python:**
   - Never replace Python-level refund thresholds, `pending`-only address changes, or repeat-contact checks with prompt-only instructions.
5. **LLM Client Resilience:**
   - Keep `MockLLMClient` 100% compatible with `tests/`.
   - Preserve `json_validate_failed` (400) retry logic, JSON prompt anchoring, and `503`/`429`/`404`/timeout failover.

---

## 7. Current Project Status

### Completed Milestones
- [x] **Core LangGraph Agent:** 6-node state machine (`router`, `retrieval`, `reasoner`, `action`, `human_approval`, `response_builder`) with `PostgresSaver` / `MemorySaver` checkpointing.
- [x] **Multi-Turn Context Memory:** Custom idempotent reducers (`append_messages`, `preserve_if_none`, `append_trace`), fresh DB order refresh per turn, sticky intent classification, multi-turn transcript + pinned facts injection in `reasoner.py`, and assistant message persistence in `response_builder.py`.
- [x] **Groq Production Reliability:** JSON prompt anchoring, `max_tokens=500`, `400 json_validate_failed` self-healing retry, `503`/`429`/timeout failover to `openai/gpt-oss-20b`, and deterministic `tool_args` backfill.
- [x] **Multimodal Vision & Policy RAG:** `inspect_damage_photo` vision pipeline, `policy_index.pkl` semantic retrieval, and interactive CLI (`src/cli.py`) supporting `/image`, Finder drag-and-drop, and HITL supervisor approval simulation.
- [x] **Automated Testing & Multi-Turn Evals:** 52+ `pytest` tests and `eval/run_evals.py` benchmarking Context Retention %, Decision/Tool Accuracy %, and P50/P95 turn & per-node latency against both `MockLLMClient` and live `GroqLLMClient`.

---

## 8. Execution Roadmap (What Needs to Be Built Further)

Implement these phases in order. Run the Verification Protocol after every change.

### Phase A: Security, Idempotency & Persistent Observability
- [ ] **A1. Order Ownership Verification (`src/agent/retrieval.py`, `src/agent/tools/order_tools.py`):**
  - Enforce `order.customer_id == state["customer_id"]` when authenticated so customers cannot view or refund another customer's order UUID. Keep a clean config/test flag so existing synthetic unit tests remain green.
- [ ] **A2. Refund Idempotency (`src/agent/tools/order_tools.py`):**
  - Before inserting a refund, check if `order.status == OrderStatus.REFUNDED` or if an active refund record already exists for `order_id`. Return a clear message instead of issuing a duplicate refund.
- [ ] **A3. Persistent Execution Traces (`docker/init.sql`, `src/agent/observability/tracer.py`):**
  - Add an `execution_traces` table in PostgreSQL (`id`, `conversation_id`, `node_name`, `latency_ms`, `input_summary`, `output_summary`, `error`, `created_at`) and persist `StepLog` entries at the end of each turn.
- [ ] **A4. LLM Token & Retry Telemetry (`src/agent/llm_client.py`):**
  - Log `prompt_tokens`, `completion_tokens`, active model (`qwen/qwen3.8-27b` vs `openai/gpt-oss-20b`), and whether a JSON retry or `503` failover occurred.
- [ ] **A5. Checkpointer Production Tuning (`src/agent/persistence.py`):**
  - Set explicit `max_size` on `psycopg_pool.ConnectionPool`, `autocommit=True`, and `prepare_threshold=None` for managed cloud pooler compatibility.
  - Register `src.agent.state` classes in `JsonPlusSerializer(allowed_msgpack_modules=...)` to support `LANGGRAPH_STRICT_MSGPACK=true` with zero console warnings.

### Phase B: FastAPI Service Layer (`src/api.py`)
- [ ] **B1. Core Endpoints (`src/api.py`):**
  - `POST /api/v1/chat`: Accepts `conversation_id`, `customer_id`, `message`, and optional image upload/URL. Invokes `app.invoke(state, config)` with `{"recursion_limit": 25}` and returns `final_response`, `status`, `order_context`, and `trace`.
  - `GET /api/v1/escalations`: Queries PostgreSQL for conversations paused in `ConversationStatus.PENDING_APPROVAL` with escalation reason and order metadata.
  - `POST /api/v1/escalations/{conversation_id}/resolve`: Accepts `{approved, reviewer, notes}` and calls `resume_approval()` to resume the interrupted thread.
  - `GET /health`: Verifies PostgreSQL pool connectivity and returns `200 OK`.
- [ ] **B2. API Hardening & Tests:**
  - Add `X-API-Key` header authentication (env-controlled) and CORS middleware.
  - Add API integration tests in `tests/test_api.py` using FastAPI's `TestClient`.

### Phase C: Containerization & Cloud Deployment
- [ ] **C1. API `Dockerfile`:** Base on `python:3.11-slim`, install `pyproject.toml` dependencies, run `python src/agent/tools/policy_rag/ingest_policies.py` during build so `policy_index.pkl` is baked into the image, and serve via `uvicorn src.api:app --host 0.0.0.0 --port 8000`.
- [ ] **C2. Update `docker-compose.yml`:** Add the `agent-api` service alongside `postgres` with `depends_on` healthcheck and `.env` wiring.
- [ ] **C3. Live Deployment:** Deploy `agent-api` + managed PostgreSQL to Railway / Render / Fly.io with `GROQ_API_KEY`, `DATABASE_URL`, `GROQ_MODEL`, and `LANGGRAPH_STRICT_MSGPACK=true`.

### Phase D: Live Demo Frontend & Documentation Polish
- [ ] **D1. Two-Tab Web UI (Next.js / React + Vite on Vercel):**
  - **Customer Chat Tab:** Chat UI with quick-fill sample Order IDs, image drag-and-drop for damaged-item claims, and a collapsible **Execution Trace** drawer displaying per-node latencies.
  - **Supervisor HITL Tab:** Live queue of `PENDING_APPROVAL` escalations with **Approve / Reject** buttons wired to `/api/v1/escalations/{id}/resolve`.
- [ ] **D2. Final `README.md` Update:** Add live demo URL, architecture diagram, HITL workflow screenshot/GIF, and the live Groq evaluation scorecard from `eval_report.json`.

---

## 9. Verification Protocol

Run these commands after every change before marking any task complete:

```bash
# 1. Run full unit, integration, and E2E test suite (must be 100% pass)
pytest tests/ -v

# 2. Run offline multi-turn eval harness (fast structural check)
python eval/run_evals.py --mock

# 3. Run live Groq multi-turn eval harness (requires GROQ_API_KEY in .env)
python eval/run_evals.py --delay 1.0
```