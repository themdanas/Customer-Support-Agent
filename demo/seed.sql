-- Synthetic fixtures for the dashboard shortcuts. Safe to reapply.
INSERT INTO customers (customer_id, full_name, email)
VALUES ('d0000000-0000-4000-8000-000000000001', 'Demo Customer', 'customer@relay.example')
ON CONFLICT (customer_id) DO NOTHING;

INSERT INTO orders (order_id, customer_id, status, total_amount, placed_at, delivered_at)
VALUES
    ('a0000000-0000-4000-8000-000000000001', 'd0000000-0000-4000-8000-000000000001', 'delivered', 64,
     now() - interval '3 days', now() - interval '1 day'),
    ('a0000000-0000-4000-8000-000000000002', 'd0000000-0000-4000-8000-000000000001', 'pending', 100, now(), NULL)
ON CONFLICT (order_id) DO NOTHING;
