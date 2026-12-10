# 🤖 AI Customer Support Agent

A stateful, observable, end-to-end customer support automation platform built with **LangGraph**, **PostgreSQL**, and **Groq LLMs**. 

The agent combines **Retrieval-Augmented Generation (RAG)**, **multimodal computer vision**, **deterministic guardrails**, and **Human-in-the-Loop (HITL)** supervisor workflows to resolve e-commerce inquiries autonomously while enforcing company policies.

---

## 📑 Table of Contents

- [Key Architecture & Capabilities](#-key-architecture--capabilities)
- [Workflow Architecture](#-workflow-architecture)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation & Environment Setup](#installation--environment-setup)
  - [Starting PostgreSQL](#starting-postgresql)
  - [Policy RAG Ingestion](#policy-rag-ingestion)
- [Running the Interactive CLI](#-running-the-interactive-cli)
  - [Attaching Photos & Vision Inspection](#attaching-photos--vision-inspection)
  - [Simulating Human Supervisor Approval](#simulating-human-supervisor-approval)
- [Programmatic API Usage](#-programmatic-api-usage)
- [Guardrails & Policy Rules](#-guardrails--policy-rules)
- [Testing](#-testing)
- [License](#-license)

---

## 🚀 Key Architecture & Capabilities

1. **Stateful LangGraph Workflow**:
   - Tracks complete conversation history and context across multiple turns using `AgentState`.
   - Thread persistence via PostgreSQL (`PostgresSaver`) with automatic pool recovery and fallback to `MemorySaver`.
   - Multi-turn context preservation (e.g., remembers order context across turns when a customer follows up with a photo).

2. **Multimodal Vision Pipeline**:
   - Supports customer-submitted photos for damaged or defective item claims via `inspect_damage_photo`.
   - Uses Groq Vision (`qwen/qwen3.8-27b`) to verify physical breakage, dents, or defects against company return policies.
   - Verified damage within 14 days of delivery auto-authorizes replacements/refunds; unverified or late claims are escalated to human supervisors.

3. **Deterministic Financial & Operational Guardrails**:
   - **Refund Protection**: Auto-approves refunds $\le \$75.00$ and $\le 80\%$ of order total; amounts exceeding either threshold are paused for human supervisor review.
   - **Address Changes**: Allowed strictly when the order is in `pending` status; rejected once `shipped` or `delivered`.
   - **Lost Packages**: Flags carrier claims and escalates for investigation.
   - **Repeat Contact Detection**: Automatically flags and escalates inquiries when an order reaches $\ge 3$ customer support tickets.

4. **Human-in-the-Loop (HITL) Workflow**:
   - Graph interrupts via conditional routing when high-risk actions or policy exceptions occur (`PENDING_APPROVAL`).
   - Supervisors can inspect reasons and approve or reject actions in real time (`resume_approval`), dynamically driving the final response.

5. **Policy Grounding (RAG)**:
   - Semantic retrieval over structured policy documents (`policies/shipping_policy.md`, `policies/refund_policy.md`) using chunked vector embeddings.

6. **Production Groq LLM Client**:
   - High-speed inference using `qwen/qwen3.8-27b` with structured JSON schema outputs and automatic fallback to `openai/gpt-oss-20b`.
   - Output token throttling (`max_tokens=350`) designed to maintain stability within free-tier rate limits.

---

## 🏛 Workflow Architecture

```mermaid
flowchart TD
    User([Customer Message / Image]) --> Router[Router Node<br/><i>Intent Classification</i>]
    
    subgraph Enrichment [Context Enrichment]
        Router --> Retrieval[Retrieval Node<br/><i>Order DB + Policy RAG + Contact History</i>]
    end

    Retrieval --> Reasoner[Reasoner Node<br/><i>LLM Structured Decision</i>]

    Reasoner --> Condition{Decision Type?}

    Condition -->|Answer| ResponseBuilder[Response Builder Node]
    Condition -->|Tool Call| Action[Action Node<br/><i>Tool Execution & Guardrails</i>]
    Condition -->|Escalate| Approval[Human Approval Node<br/><i>HITL Interrupt</i>]

    Action -->|Requires Supervisor Review| Approval
    Action -->|Success / Direct Outcome| ResponseBuilder

    Approval -->|Supervisor Resumes a/r| ResponseBuilder
    ResponseBuilder --> Output([Final Response & Execution Trace])
```

---

## 📂 Project Structure

```
support-agent/
├── docker/
│   ├── init.sql                     # PostgreSQL schema and initial seed data
│   └── postgres.Dockerfile          # Database container definition
├── data/
│   ├── schema.sql                   # Reference PostgreSQL database DDL
│   └── generate_synthetic_data.py   # Script to populate mock orders and tickets
├── policies/
│   ├── refund_policy.md             # E-commerce refund and damaged item policies
│   └── shipping_policy.md           # Shipping, delivery, and address change rules
├── src/
│   ├── cli.py                       # Interactive CLI with multimodal image support
│   └── agent/
│       ├── state.py                 # Pydantic models & TypedDict AgentState
│       ├── graph.py                 # LangGraph state machine & conditional edges
│       ├── llm_client.py            # Groq & Mock LLM abstraction layer
│       ├── persistence.py           # PostgreSQL connection pool & checkpointer
│       ├── router.py                # Intent classification node
│       ├── retrieval.py             # Multi-turn order & policy RAG retrieval node
│       ├── reasoner.py              # LLM decision synthesis node
│       ├── action.py                # Tool dispatch & execution node
│       ├── human_approval.py        # HITL interrupt pause/resume logic
│       ├── response_builder.py      # Final empathetic response generation node
│       ├── observability/
│       │   ├── logger.py            # Node execution tracing decorator
│       │   └── tracer.py            # Latency and step log collectors
│       └── tools/
│           ├── order_tools.py       # Refunds, address changes, damaged goods tools
│           ├── customer_tools.py    # Customer profile, ticket history & repeat contacts
│           ├── vision_tools.py      # Multimodal photo damage inspection tool
│           └── policy_rag/
│               ├── vector_store.py  # Local vector store implementation
│               └── ingest_policies.py # Policy chunking & index builder
├── tests/                           # 52 unit, integration, and E2E tests
│   ├── test_approval_flow.py        # HITL pause/resume & persistence tests
│   ├── test_cli.py                  # CLI interaction, parsing, & image input tests
│   ├── test_full_workflow.py        # End-to-end customer journeys
│   ├── test_guardrails.py           # Refund thresholds & policy constraint tests
│   ├── test_llm_client.py           # Intent & structured decision tests
│   ├── test_nodes.py                # Individual graph node tests
│   └── test_tools.py                # Order, customer, and vision tool tests
├── docker-compose.yml               # PostgreSQL 16 container service
├── pyproject.toml                   # PEP 621 package specification
└── .env.example                     # Environment template
```

---

## 🛠 Getting Started

### Prerequisites
- **Python 3.11+**
- **Docker & Docker Compose** (for PostgreSQL)
- **Groq API Key** (for live LLM inference & vision verification)

### Installation & Environment Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd support-agent
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv .bot_env
   source .bot_env/bin/activate
   ```

3. **Install the package in editable mode**:
   ```bash
   pip install -e .
   ```

4. **Configure your environment**:
   ```bash
   cp .env.example .env
   ```
   Add your Groq API key in `.env`:
   ```ini
   GROQ_API_KEY=gsk_your_groq_api_key_here
   DATABASE_URL=postgresql://postgres:postgres@localhost:5432/support_agent
   GROQ_MODEL=qwen/qwen3.8-27b
   PYTHONPATH=.
   ```

### Starting PostgreSQL

Start the PostgreSQL 16 Alpine container with the preconfigured schema:
```bash
docker compose up -d postgres
```
Verify the container is healthy:
```bash
docker compose ps
```

Compose applies the checked-in schema to a new PostgreSQL volume. To generate
synthetic customers, orders, and tickets for a local demo, run:

```bash
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/support_agent \
  python data/generate_synthetic_data.py --customers 20 --seed 42
```

The test suite creates its own fixtures. Point `DATABASE_URL` at an isolated
database initialized with `docker/init.sql` when running it.

### Policy RAG Ingestion

Build the vector index from markdown policy documents (`policies/`):
```bash
python src/agent/tools/policy_rag/ingest_policies.py
```
This produces `policy_index.pkl`, ready for semantic similarity search in `retrieval_node`.

---

## 💻 Running the Interactive CLI

Launch the interactive command-line interface:
```bash
SUPPORT_AGENT_CUSTOMER_ID='your-customer-uuid' python src/cli.py
```

Use a customer UUID from the local database to access that customer's orders.
You can also select an account in the CLI with `/customer <customer UUID>`.
At the `Customer UUID:` prompt, paste the UUID by itself or as `customer_id: <UUID>`.
The CLI resumes the pending request after you select the account.
To find the customer UUID for a demo order, run:

```bash
docker compose exec postgres psql -U postgres -d support_agent \
  -c "SELECT customer_id, order_id, status FROM orders ORDER BY placed_at DESC LIMIT 10;"
```

### Attaching Photos & Vision Inspection

When reporting a damaged or defective item, you can attach photos directly through the CLI:

1. **Slash Command with Message**:
   ```text
   Customer: /image /Users/alex/Desktop/broken_screen.png The screen is completely cracked
   ```
2. **Interactive Prompt**:
   ```text
   Customer: /image
   📸 [Image Attachment Mode]
      Enter image file path or URL: /path/to/damage.jpg
      Message or notes (press Enter to skip): Arrived damaged in box
   ```
3. **Finder Drag & Drop / Direct Paste**:
   - Drag and drop an image file directly from macOS Finder into the terminal window.
   - Or paste a public image URL (`https://.../photo.jpg`).
   The CLI automatically normalizes terminal-escaped spaces (`\ `), removes surrounding quotes, and extracts the file path.

### Simulating Human Supervisor Approval

If an action violates policy limits (e.g. requesting a refund exceeding \$75.00 or reporting an unconfirmed damaged item), the agent pauses execution:

```text
[⚠️ ESCALATION] Request paused for supervisor review: amount $150.00 exceeds $75.00 threshold
Supervisor Action: (a)pprove / (r)eject? [a/r]: a
[✅ Resumed] Graph resumed with supervisor decision.

Agent: Your request has been approved and processed. Refund of $150.00 approved and processed (refund_id=12)
```

---

## 🐍 Programmatic API Usage

You can invoke the graph in Python workflows:

```python
import uuid
from src.agent.graph import build_graph
from src.agent.llm_client import get_llm_client
from src.agent.persistence import get_checkpointer, get_thread_config

# Initialize components
llm = get_llm_client()
checkpointer = get_checkpointer(use_postgres=True)
app = build_graph(llm, checkpointer=checkpointer)

thread_id = f"conv-{uuid.uuid4().hex[:8]}"
config = get_thread_config(thread_id)

# Execute turn with image attachment
state = {
    "conversation_id": thread_id,
    "customer_id": "cust-1001",
    "image_source": "/path/to/cracked_screen.jpg",
    "messages": [
        {
            "role": "user",
            "content": "[Image attached: /path/to/cracked_screen.jpg] Order 11111111-1111-1111-1111-111111111111 arrived damaged.",
            "image_source": "/path/to/cracked_screen.jpg",
        }
    ],
}

result = app.invoke(state, config=config)
print("Agent Response:", result["final_response"])
print("Status:", result["status"])
```

---

## 🛡 Guardrails & Policy Rules

| Operation | Condition / Policy | Automated Behavior | Escalation Behavior |
| :--- | :--- | :--- | :--- |
| **Refund** | Amount $\le \$75.00$ AND $\le 80\%$ order total | Auto-approved & recorded in database | Pauses graph for human supervisor review |
| **Address Change** | Order status is `pending` | Address updated in database | Prohibited if order is `shipped` or `delivered` |
| **Damaged Items** | Delivered within 14 days + Photo provided | Multimodal vision verifies damage $\rightarrow$ Auto-authorizes refund/replacement | Escalates if $>14$ days old or image damage unverified |
| **Lost Package** | Delivery delay reported | Creates carrier claim ticket | Escalates to human agent for carrier trace |
| **Repeat Contacts** | Customer reaches $\ge 3$ tickets on order | Flagged during retrieval | Reasoner routes directly to human escalation |

---

## 🧪 Testing

The repository includes a 52-test suite covering guardrails, persistence, multimodal tools, CLI parsing, and multi-turn workflows.

### Run All Tests
```bash
pytest tests/ -v
```

### Run Specific Test Modules
```bash
# Test deterministic guardrails and refund thresholds
pytest tests/test_guardrails.py -v

# Test multimodal vision and order tools
pytest tests/test_tools.py -v

# Test CLI parsing and commands
pytest tests/test_cli.py -v

# Test multi-turn end-to-end conversation flows
pytest tests/test_full_workflow.py -v
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

### Upgrade an existing PostgreSQL database

Apply the handoff and trace migrations before starting the updated agent.

```sh
docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U postgres -d support_agent < migrations/001_durable_handoffs.sql
docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U postgres -d support_agent < migrations/002_allow_anonymous_escalations.sql
```

Fresh databases get these changes from `docker/init.sql`. For deployed agents, set
`SUPPORT_AGENT_REQUIRE_POSTGRES=true` and `LANGGRAPH_STRICT_MSGPACK=true` to require
durable checkpoints and enforce the checkpoint serializer allowlist.


### Run the FastAPI service locally

Start PostgreSQL, apply the migrations above, and install the project with `pip install -e .`.
Set these values in `.env` using a customer UUID from the synthetic database and distinct
keys for every customer and supervisor.

```dotenv
SUPPORT_AGENT_CUSTOMER_KEYS={"<customer UUID>":"<customer API key>"}
SUPPORT_AGENT_SUPERVISOR_KEYS={"demo-reviewer":"<supervisor API key>"}
SUPPORT_AGENT_DEMO_ORIGIN=http://localhost:5173
```

```sh
uvicorn src.api:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/health
```

- Send JSON containing `message` to `POST /api/v1/chat` with the customer's
  `X-API-Key`. Use the returned `conversation_id` in subsequent requests.
- For a photo, send multipart form data with `message`, an optional `conversation_id`,
  and an `image` file. JPEG, PNG, and WebP uploads are limited to 4 MiB and 12 megapixels.
- With the supervisor's `X-API-Key`, use `GET /api/v1/escalations` to locate a case.
  Send `case_id`, `approved`, and optional `notes` to
  `POST /api/v1/escalations/{conversation_id}/resolve`.
- With the customer's key, use `GET /api/v1/chat/{conversation_id}` to read the
  reply and status after the supervisor decision.

### Preview the demo UI locally

With the Python project dependencies installed, start PostgreSQL and launch the
Vite UI and API together.

```sh
docker compose up -d --wait postgres
npm --prefix demo ci
python demo/run.py
```

Choose a supervisor key at the prompt. Open `http://127.0.0.1:5173`. The
launcher creates a separate local PostgreSQL database named
`support_agent_ui_demo`, seeds two synthetic orders, and runs the mock reasoning
client. Local uploads that cannot be verified automatically go to the supervisor
queue. The browser starts with access to the synthetic customer. Enter the key
you chose in the Supervisor view.

- **Track an order** fills the composer with a sample order number. Send it and
  ask a follow-up to see the pinned order and execution trace.
- **Report damage** fills in the delivered order. Attach a photo and send it.
  Open the supervisor queue to review the case.
- **Request a refund** fills in a $90 refund on a $100 order. Approve or reject
  the case in the supervisor queue and return to the customer view to see the
  committed outcome. An approved refund remains recorded in the demo database.

### Run the containerized API

Configure the customer and supervisor keys in `.env` as described above. Run:

```sh
docker compose up -d --build --wait agent-api
curl --fail http://127.0.0.1:8000/health
```

The API image installs the Python 3.11 dependencies from `docker/requirements.lock`
and builds its policy index from the checked-in Markdown. To switch back to
the local demo launcher, run `docker compose stop agent-api` to release port 8000.

### Deploy the API and dashboard

1. Provision a dedicated PostgreSQL 16 demo database. Set `DATABASE_URL` in
   your shell to its connection string. Initialize a **new, empty database**
   and load the dashboard fixtures:

   ```sh
   psql "$DATABASE_URL" -X -v ON_ERROR_STOP=1 -f docker/init.sql &&
   psql "$DATABASE_URL" -X -v ON_ERROR_STOP=1 --single-transaction -f demo/seed.sql
   ```

   For an existing demo database, run the two files in `migrations/` in numeric
   order using `psql "$DATABASE_URL" -X -v ON_ERROR_STOP=1 -f <file>`, then load
   the seed file. Reapplying the seed preserves existing order and refund state.
2. Deploy the root Dockerfile as a web service. Set `DATABASE_URL`,
   `SUPPORT_AGENT_CUSTOMER_KEYS` (map the synthetic customer
   `d0000000-0000-4000-8000-000000000001` to a key), and
   `SUPPORT_AGENT_SUPERVISOR_KEYS` in the host's secret settings. Set
   `SUPPORT_AGENT_DEMO_ORIGIN` to the dashboard's exact HTTPS origin. The image
   listens on `PORT` (default 8000) and serves readiness at `/health`.
   Set `GROQ_API_KEY` for live reasoning or omit it for the mock client.
3. Publish the dashboard as a static site with `demo` as its root. Set
   `VITE_API_BASE` to the API's HTTPS origin at build time, build with
   `npm ci && npm run build`, and publish `dist/`. Enter the demo customer or
   supervisor key in the corresponding view.
4. Check the public health endpoint, track the delivered order, and ask a
   follow-up in the same thread. Submit the sample refund, restart the API
   while it awaits approval, and resolve it in the Supervisor tab. Check the
   committed outcome in the customer conversation.
