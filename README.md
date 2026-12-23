# AI Customer Support Agent

An e-commerce support demo built with LangGraph, FastAPI, PostgreSQL, and Groq. Customers can track orders, upload damage photos, and request refunds. Supervisors can approve or reject escalations, and customers can see the decision in their conversation. The demo uses synthetic orders and simulated transactions.

## Try the live demo

[Open the public dashboard](https://customer-support-agent-3a9h.onrender.com)

Use these credentials for the synthetic customer account:

- **Customer API key** — `9fa0de2efbf9ed0a16face498ff7c12af2d86c1551cffc13`
- **Customer ID** — `3b603624-ab3f-493c-b069-1def1cf9f777`
- **Sample order ID** — `0045ac7a-cee7-42e0-8f50-5bdf622395ac`

1. In the **Customer** tab, paste the API key and click **Continue**. The key identifies the customer account.
2. Send `Where is my order 0045ac7a-cee7-42e0-8f50-5bdf622395ac?` and ask a follow-up in the same conversation.
3. Open **Execution trace** to see which steps ran and how long they took.

The **Supervisor** tab requires a separate reviewer key.

## Architecture

The React dashboard and the debug CLI use the same support workflow. FastAPI authenticates customer and supervisor requests, validates uploads, and checks conversation ownership. LangGraph coordinates the conversation, while PostgreSQL stores orders, refunds, review cases, checkpoints, and redacted traces.

```mermaid
flowchart TD
    Input[Customer message or photo] --> Router[Route intent]
    Router --> Retrieval[Retrieve order, contact history, and policies]
    Retrieval --> Reasoner[Reason over verified context]
    Reasoner -->|Answer| Reply[Build reply and execution trace]
    Reasoner -->|Tool call| Action[Apply guardrails and run tool]
    Reasoner -->|Escalate| Review[Pause for supervisor review]
    Action -->|Direct outcome| Reply
    Action -->|Review required| Review
    Review -->|Approve or reject| Reply
```

## Implementation

- **Conversation state.** The graph keeps recent messages and a verified order reference across turns. Retrieval refreshes the order from PostgreSQL so replies reflect current state.
- **Policy grounding.** The retriever searches a local index of Markdown policies. Groq returns structured decisions for answers, tool calls, or escalation. A mock client supports local development and tests.
- **Order tools.** Python verifies ownership and applies business rules before changing state. A refund can be automatic only if it is at most $75 and at most 80% of the order total. Database checks prevent duplicate active refunds. Address changes are allowed only for pending orders.
- **Damage claims.** The API validates JPEG, PNG, and WebP uploads before the vision tool inspects them. Late claims and photos that cannot be verified go to supervisor review.
- **Supervisor handoff.** An escalation pauses the graph and creates a durable case. The supervisor's decision applies to that exact case and linked action. The customer view reads the committed outcome and shows per-node timings.

The main entry points are [the React dashboard](demo/), [the FastAPI service](src/api.py), [the LangGraph workflow](src/agent/graph.py), and [the database schema](docker/init.sql).

## Run locally

Requires Python 3.11+, Node.js 20.19+ or 22.12+, and Docker Compose.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
docker compose up -d --wait postgres
npm --prefix demo ci
python demo/run.py
```

Open [the local dashboard](http://127.0.0.1:5173). The launcher seeds a separate demo database and uses the mock reasoning client, which gives scripted replies. To get replies from the real model, set `GROQ_API_KEY` in `.env` and run `python demo/run.py --live`. Enter the key you chose at startup to open the Supervisor queue.

Try the sample order shortcuts to track an order across turns, upload a damage photo, or request a refund that requires review. In the Supervisor tab, approve or reject the case, then return to the customer conversation to see the outcome.

For interactive debugging, run `python -m src.cli`. Select an account with `/customer <customer UUID>`, then send the order UUID in a separate message. Use `/image <path>` to attach a local photo.

## API and deployment

The [local API docs](http://127.0.0.1:8000/docs) list the chat, escalation, and health endpoints. Customer and supervisor routes use separate `X-API-Key` credentials.

The root Dockerfile serves the API. Configure PostgreSQL, credentials, and the dashboard origin using [.env.example](.env.example). Use [docker/init.sql](docker/init.sql) for a fresh database or apply the [migrations](migrations/) in order for an existing one. Load [demo/seed.sql](demo/seed.sql) for the sample orders.

Run the API container locally with `docker compose up -d --build --wait agent-api`. Check readiness at `GET /health`. Stop the API container before using the local demo launcher, since both use port 8000.

To build the dashboard for hosting, set `VITE_API_BASE` to the API's HTTPS origin, run `npm ci && npm run build` in `demo/`, and publish `demo/dist/`.

## Verification

Run against an initialized PostgreSQL test database. The live evaluation requires `GROQ_API_KEY`.

```sh
python -m pytest tests/ -v
python eval/run_evals.py --mock
python eval/run_evals.py --delay 1.0
```

See [design.md](design.md) for the graph and [plan.md](plan.md) for the roadmap.
