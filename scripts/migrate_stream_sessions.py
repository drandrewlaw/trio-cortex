"""Add stream session persistence tables and columns.

Usage:
    python scripts/migrate_stream_sessions.py
    DATABASE_URL=postgresql://... python scripts/migrate_stream_sessions.py
"""

from __future__ import annotations

import os
import sqlite3


DB_PATH = os.environ.get(
    "TRIO_DB_PATH",
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "trio-core",
        "data",
        "trio_console.db",
    ),
)
PG_URL = os.environ.get("DATABASE_URL", "")


SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS stream_sessions (
    session_id TEXT PRIMARY KEY,
    provider_type TEXT NOT NULL,
    source_url TEXT NOT NULL,
    state TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL,
    activated_at TIMESTAMP,
    closed_at TIMESTAMP,
    metadata_json TEXT DEFAULT '{}',
    error TEXT,
    retry_count INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_stream_sessions_state
    ON stream_sessions(state);
"""


POSTGRES_SCHEMA = """
CREATE TABLE IF NOT EXISTS stream_sessions (
    session_id TEXT PRIMARY KEY,
    provider_type TEXT NOT NULL,
    source_url TEXT NOT NULL,
    state TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    activated_at TIMESTAMPTZ,
    closed_at TIMESTAMPTZ,
    metadata_json JSONB DEFAULT '{}',
    error TEXT,
    retry_count INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_stream_sessions_state
    ON stream_sessions(state);
"""


def migrate_sqlite(db_path: str = DB_PATH) -> None:
    print(f"SQLite: {db_path}")
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30)
    try:
        conn.executescript(SQLITE_SCHEMA)
        try:
            conn.execute("ALTER TABLE observations ADD COLUMN session_id TEXT")
            print("Added observations.session_id")
        except sqlite3.OperationalError:
            print(
                "observations.session_id already exists or observations table missing"
            )
        conn.commit()
    finally:
        conn.close()


def migrate_postgres(database_url: str = PG_URL) -> None:
    import psycopg

    print(f"PostgreSQL: {database_url}")
    conn = psycopg.connect(database_url, autocommit=False)
    try:
        cur = conn.cursor()
        cur.execute(POSTGRES_SCHEMA)
        cur.execute("ALTER TABLE observations ADD COLUMN IF NOT EXISTS session_id TEXT")
        conn.commit()
    finally:
        conn.close()


def migrate() -> None:
    if PG_URL.startswith("postgresql://"):
        migrate_postgres(PG_URL)
    else:
        migrate_sqlite(DB_PATH)


if __name__ == "__main__":
    migrate()
