# System Design — AI Customer Support Agent (`support-agent`)

## 1. Architecture Overview

`support-agent` is a stateful, deterministic-guardrail customer support automation system built on **LangGraph**, **PostgreSQL 16**, and **Groq LLMs** (`qwen/qwen3.8-27b` with automatic failover to `openai/gpt-oss-20b`). It separates **probabilistic reasoning** (intent routing, policy synthesis, empathetic drafting) from **deterministic business logic** (database state, financial thresholds, vision policy rules, and Human-in-the-Loop interrupts).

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