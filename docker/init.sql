CREATE EXTENSION IF NOT EXISTS pgcrypto;



-- Enums

CREATE TYPE order_status AS ENUM(
    'pending', 'shipped', 'delivered', 'returned', 'refunded'
);

CREATE TYPE ticket_status AS ENUM(
    'open', 'pending_customer', 'pending_agent', 'resolved', 'escalated'
);

CREATE TYPE refund_status AS ENUM(
    'requested', 'approved', 'rejected', 'processed'
);

CREATE TYPE escalation_priority AS ENUM(
    'low', 'medium', 'high'
);

CREATE TYPE escalation_source AS ENUM(
    'reasoner', 'action'
);



-- customers

CREATE TABLE customers (
    customer_id  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    full_name    TEXT NOT NULL,
    email        TEXT NOT NULL UNIQUE,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);



--orders

CREATE TABLE orders (
    order_id        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    customer_id     UUID NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    status          order_status NOT NULL DEFAULT 'pending',
    total_amount    NUMERIC(10, 2) NOT NULL CHECK (total_amount >= 0),
    placed_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    delivered_at    TIMESTAMPTZ,
    CONSTRAINT delivered_after_placed CHECK (
        delivered_at IS NULL OR delivered_at >= placed_at
    )
);

CREATE INDEX idx_orders_customer_id ON orders(customer_id);
CREATE INDEX idx_orders_status ON orders(status);



--order items

CREATE TABLE order_items (
    item_id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    order_id        UUID NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    product_name    TEXT NOT NULL,
    quantity        INTEGER NOT NULL CHECK (quantity > 0),
    unit_price      NUMERIC(10, 2) NOT NULL CHECK (unit_price >= 0)
);

CREATE INDEX idx_order_items_order_id ON order_items(order_id);



--suport ticket

CREATE TABLE support_tickets (
    ticket_id       UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    customer_id     UUID NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    order_id        UUID REFERENCES orders(order_id) ON DELETE SET NULL,
    subject         TEXT NOT NULL,
    status          ticket_status NOT NULL DEFAULT 'open',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    resolved_at     TIMESTAMPTZ,
    CONSTRAINT resolved_after_created CHECK (
        resolved_at IS NULL OR resolved_at >= created_at
    )
);

CREATE INDEX idx_tickets_customer_id ON support_tickets(customer_id);
CREATE INDEX idx_tickets_order_id ON support_tickets(order_id);
CREATE INDEX idx_tickets_status ON support_tickets(status);


--refunds

CREATE TABLE refunds (
    refund_id       UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    order_id        UUID NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    ticket_id       UUID REFERENCES support_tickets(ticket_id) ON DELETE SET NULL,
    amount          NUMERIC(10, 2) NOT NULL CHECK (amount >= 0),
    status          refund_status NOT NULL DEFAULT 'requested',
    reason          TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    processed_at    TIMESTAMPTZ
);

CREATE INDEX idx_refunds_order_id ON refunds(order_id);
CREATE INDEX idx_refunds_ticket_id ON refunds(ticket_id);

-- escaltions(mirros EscaltationRecord in state.py)

CREATE TABLE escalations (
    escalation_id   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    ticket_id       UUID NOT NULL REFERENCES support_tickets(ticket_id) ON DELETE CASCADE,
    reason          TEXT NOT NULL,
    priority        escalation_priority NOT NULL,
    source_node     escalation_source NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_escalations_ticket_id ON escalations(ticket_id);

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
