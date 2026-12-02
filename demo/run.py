"""Launch the local demo with its own PostgreSQL database and synthetic fixtures."""
from __future__ import annotations

import getpass
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

import psycopg

ROOT = Path(__file__).resolve().parents[1]
DATABASE = "postgresql://postgres:postgres@127.0.0.1:5432/support_agent_ui_demo"
CUSTOMER = "d0000000-0000-4000-8000-000000000001"


def prepare_database() -> None:
    with psycopg.connect(
        "postgresql://postgres:postgres@127.0.0.1:5432/postgres",
        autocommit=True,
        connect_timeout=5,
    ) as conn:
        conn.execute("SELECT pg_advisory_lock(73142554)")
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname = 'support_agent_ui_demo'").fetchone():
            conn.execute("CREATE DATABASE support_agent_ui_demo")
        with psycopg.connect(DATABASE, autocommit=True) as demo:
            if demo.execute("SELECT to_regclass('public.orders')").fetchone()[0] is None:
                demo.execute((ROOT / "docker" / "init.sql").read_text())
            with demo.transaction():
                demo.execute(
                    """
                    INSERT INTO customers (customer_id, full_name, email)
                    VALUES (%s, 'Demo Customer', 'customer@relay.example')
                    ON CONFLICT (customer_id) DO NOTHING
                    """,
                    (CUSTOMER,),
                )
                demo.execute(
                    """
                    INSERT INTO orders (order_id, customer_id, status, total_amount, placed_at, delivered_at)
                    VALUES
                        ('a0000000-0000-4000-8000-000000000001', %s, 'delivered', 64,
                         now() - interval '3 days', now() - interval '1 day'),
                        ('a0000000-0000-4000-8000-000000000002', %s, 'pending', 100, now(), NULL)
                    ON CONFLICT (order_id) DO NOTHING
                    """,
                    (CUSTOMER, CUSTOMER),
                )


def main() -> None:
    supervisor_key = os.getenv("SUPPORT_DEMO_SUPERVISOR_KEY") or getpass.getpass("Choose a local supervisor key: ")
    if not supervisor_key.strip():
        raise SystemExit("A supervisor key is required.")
    prepare_database()
    customer_key = secrets.token_urlsafe(32)
    api_env = {
        **os.environ,
        "DATABASE_URL": DATABASE,
        "SUPPORT_AGENT_CUSTOMER_KEYS": json.dumps({CUSTOMER: customer_key}),
        "SUPPORT_AGENT_SUPERVISOR_KEYS": json.dumps({"local-supervisor": supervisor_key.strip()}),
        "SUPPORT_AGENT_DEMO_ORIGIN": "http://127.0.0.1:5173",
        "SUPPORT_AGENT_REQUIRE_POSTGRES": "true",
        "LANGGRAPH_STRICT_MSGPACK": "true",
        "GROQ_API_KEY": "",
        "GROK_API_KEY": "",
    }
    # The browser receives only the customer credential for this isolated local demo.
    ui_env = {
        key: value for key, value in os.environ.items()
        if key not in {"SUPPORT_DEMO_SUPERVISOR_KEY", "SUPPORT_AGENT_SUPERVISOR_KEYS"}
    }
    ui_env["VITE_DEMO_CUSTOMER_KEY"] = customer_key
    ui_env["VITE_API_BASE"] = ""
    processes = []
    try:
        processes.append(subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "src.api:app", "--host", "127.0.0.1", "--port", "8000"],
            cwd=ROOT, env=api_env,
        ))
        processes.append(subprocess.Popen(
            ["node", "node_modules/vite/bin/vite.js"], cwd=ROOT / "demo", env=ui_env,
        ))
        while all(process.poll() is None for process in processes):
            time.sleep(0.3)
        raise SystemExit(next(process.returncode or 1 for process in processes if process.returncode is not None))
    except KeyboardInterrupt:
        pass
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()


if __name__ == "__main__":
    main()
