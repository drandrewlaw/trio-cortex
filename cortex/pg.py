"""Shared PG connection helper for sync cortex code.

Usage:
    from cortex.pg import db_conn

    with db_conn() as conn:
        rows = conn.execute("SELECT * FROM cameras WHERE id = ?", (cam_id,)).fetchall()

Accepts SQLite-style ? placeholders (auto-converted to PG %s).
Requires DATABASE_URL env var.
"""

from __future__ import annotations

import re
from contextlib import contextmanager

from cortex.config import get_config


def _convert_placeholders(sql: str) -> str:
    """Replace SQLite-style ? placeholders with PG %s.

    Only replaces ? outside of string literals to avoid mangling
    SQL like ``LIKE '%foo%'`` or ``'what?'``.
    """
    # Split on single-quoted string literals, replace ? only outside them
    parts = re.split(r"('(?:[^'\\]|\\.)*')", sql)
    for i in range(0, len(parts), 2):  # even indices are outside quotes
        parts[i] = parts[i].replace("?", "%s")
    return "".join(parts)


class _PgWrapper:
    """Wraps psycopg connection to accept SQLite-style ? placeholders."""

    def __init__(self, conn):
        self._conn = conn

    def execute(self, sql: str, params=None):
        sql = _convert_placeholders(sql)
        return self._conn.execute(sql, params)

    def close(self):
        self._conn.close()


@contextmanager
def db_conn():
    """PG connection context manager. Accepts SQLite-style ? placeholders."""
    url = get_config().database_url
    if not url:
        raise RuntimeError("DATABASE_URL not set")
    import psycopg

    raw = psycopg.connect(url, autocommit=True)
    conn = _PgWrapper(raw)
    try:
        yield conn
    finally:
        conn.close()
