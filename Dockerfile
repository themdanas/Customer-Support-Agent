FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SUPPORT_AGENT_REQUIRE_POSTGRES=true \
    LANGGRAPH_STRICT_MSGPACK=true
WORKDIR /app

COPY docker/requirements.lock docker/requirements.lock
RUN python -m pip install --no-cache-dir -r docker/requirements.lock
COPY pyproject.toml README.md ./
COPY src/ src/
COPY api/ api/
COPY policies/ policies/
RUN python -m pip install --no-cache-dir --no-deps . \
    && python -m pip check \
    && python -m src.agent.tools.policy_rag.ingest_policies

USER 65532:65532
EXPOSE 8000
CMD ["sh", "-c", "exec python -m uvicorn src.api:app --host 0.0.0.0 --port \"${PORT:-8000}\""]
