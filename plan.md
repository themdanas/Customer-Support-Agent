# Support agent execution plan

Ship a public portfolio demo backed by synthetic data. A customer can ask about an order or policy, follow up in the same conversation, and submit a damage photo. A supervisor can find a pending case, approve or reject it, and see the outcome reflected in the conversation. Commerce actions in the demo use simulated data and clearly labeled outcomes.

The six-node LangGraph workflow, CLI, conversation memory, policy retrieval, vision inspection, and evaluation harness already exist. The work below turns that prototype into a reproducible service and a live demo. Follow the coding and verification rules in [agents.md](agents.md) and use [design.md](design.md) for the intended workflow.

## Phase A — Make the agent safe to expose

### First PR — Reproducible setup, ownership, and refund idempotency

- [x] Track the PostgreSQL schema used by Compose. Provide a forward migration for existing databases where schema changes are required. Keep synthetic seed data separate and document how to create repeatable test fixtures.
- [x] Declare the missing Groq and PostgreSQL checkpoint dependencies. Verify installation and database initialization from a fresh checkout.
- [x] Scope explicit order lookups, remembered orders, and order tools to the trusted customer identity. Verify ownership again when dispatching a tool, including when its proposed order ID differs from the retrieved order. Preserve offline tests through explicit fixture setup.
- [x] Make the duplicate-refund check and write atomic. Block requests for already-refunded orders and orders with an active refund. Test repeated and concurrent requests against PostgreSQL.
- [x] Add regression coverage for attempts to read or act on another customer's order, a failed lookup after switching orders, and duplicate refund requests.

**Done when** a fresh checkout can run the database-backed suite, cross-customer requests return no order data and create no side effects, and concurrent requests create at most one active refund.

### Second PR — Durable handoffs and observability

- [x] Persist each escalation with a case ID, conversation ID, customer ID, reason, and exact action or refund ID where applicable. Make writes replay-safe across graph interrupt and resume. Fix the mismatch between the escalation source written by the node and the database enum.
- [x] Resolve only the specific pending case and action. Record reviewer identity and decision. Report success after the outcome is committed, and treat repeated resolve requests as retries of the same case.
- [x] Reconcile direct escalation routing with the design diagram. Obtain explicit approval before changing graph edges, as required by [agents.md](agents.md).
- [x] Persist redacted per-turn execution traces, including interrupted turns. Capture prompt and completion tokens, active model, JSON retries, and provider failovers.
- [x] Finish production Postgres checkpoint configuration, including managed pooler compatibility and strict msgpack serialization. Require durable storage in deployed environments and retain in-memory mode for local development and testing.

**Done when** a pending case survives restart, appears once in storage, and updates only its intended record after review. The Phase A gate is a passing full test suite, a passing offline eval, and six of six live scenarios with no strict msgpack warnings.

## Phase B — Build the FastAPI service

- [x] Add `src/api.py` with `POST /api/v1/chat`, `GET /api/v1/escalations`, `POST /api/v1/escalations/{conversation_id}/resolve`, and `GET /health`.
- [x] Authenticate customer and supervisor requests. Derive customer and reviewer identity from the authenticated request, enforce thread ownership, and keep review endpoints supervisor-only. Use environment-configured API credentials and restrict CORS to the demo origin.
- [x] Accept validated image uploads with type and size limits. Keep local file paths confined to the CLI. Treat failed or unavailable vision verification as a review case.
- [x] Return the reply, workflow status, and safe order and trace fields. Keep internal exceptions and sensitive customer data out of public responses.
- [x] Add FastAPI integration tests for multi-turn chat, image validation, thread ownership, supervisor authorization, approval and rejection, and database readiness.

**Done when** the local API can run a customer conversation through a durable supervisor decision and the tests cover the customer and supervisor access boundaries.

## Local UI prototype — Before Phase C

- [x] Build the customer view with sample order shortcuts, multi-turn chat, image upload, pending review status, and an execution trace.
- [x] Build the protected supervisor view with a pending queue and approve or reject controls. Show the committed outcome in both views.
- [x] Exercise multi-turn order tracking, damage photo review, and committed supervisor decisions through the local Vite proxy.

## Phase C — Containerize and deploy

- [x] Build the API image with pinned runtime dependencies and a policy index generated from the checked-in Markdown. Add the API service to Compose with a PostgreSQL health dependency.
- [ ] Deploy the API and managed PostgreSQL to the selected host. Apply migrations, seed synthetic demo orders, and configure secrets and production checkpointing.
- [ ] Smoke-test HTTPS health, multi-turn chat, and supervisor review against the deployed service. Verify that pending cases survive an API restart.

**Done when** the live API passes the smoke tests with managed PostgreSQL.

## Phase D — Publish the demo and finish documentation

- [ ] Connect the local UI to the deployed API and verify the three demo journeys against the live service.
- [ ] Update the README with the live demo link, the architecture diagram, a walkthrough of the supervisor flow, and the measured live evaluation results.

**Done when** a reviewer can open the public demo and complete all three journeys using the supplied synthetic data.

## Verification after code changes

Run the project verification protocol from the repository root with the project environment active, an isolated PostgreSQL test database, and a configured Groq key for the live run.

```sh
pytest tests/ -v
python eval/run_evals.py --mock
python eval/run_evals.py --delay 1.0
```

Record failures and unavailable checks before marking a milestone complete. The local baseline includes 69 passing tests and six passing scenarios in both the mock and live Groq evaluations. Public HTTPS and managed PostgreSQL verification are pending.
