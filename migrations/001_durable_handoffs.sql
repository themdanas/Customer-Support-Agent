BEGIN;

ALTER TABLE escalations
    ADD COLUMN IF NOT EXISTS conversation_id TEXT,
    ADD COLUMN IF NOT EXISTS action_name TEXT,
    ADD COLUMN IF NOT EXISTS refund_id UUID REFERENCES refunds(refund_id) ON DELETE SET NULL,
    ADD COLUMN IF NOT EXISTS approved BOOLEAN,
    ADD COLUMN IF NOT EXISTS reviewer TEXT,
    ADD COLUMN IF NOT EXISTS review_notes TEXT,
    ADD COLUMN IF NOT EXISTS reviewed_at TIMESTAMPTZ;

CREATE INDEX IF NOT EXISTS idx_escalations_pending
    ON escalations(conversation_id) WHERE reviewed_at IS NULL;

CREATE TABLE IF NOT EXISTS execution_traces (
    id UUID PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    node_name TEXT NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL,
    input_summary TEXT NOT NULL,
    output_summary TEXT NOT NULL,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_execution_traces_conversation
    ON execution_traces(conversation_id, created_at);

COMMIT;
