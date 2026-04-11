"""Database access layer — abstracts SQLite (dev) / PostgreSQL (prod).

All pipeline data goes through this module instead of direct JSON file I/O.
Set DATABASE_URL=postgresql://user:pass@host:5432/dbname for PostgreSQL.
Without DATABASE_URL, falls back to local SQLite (zero-config dev).
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

from cortex.config import get_config

logger = logging.getLogger("cortex.db")

# Default DB path for SQLite mode
_DEFAULT_DB = str(
    Path(__file__).resolve().parent.parent.parent
    / "trio-core"
    / "data"
    / "trio_console.db"
)


def _pg_available() -> bool:
    try:
        import psycopg  # noqa: F401

        return True
    except ImportError:
        return False


class TrioDBBase:
    """Synchronous database access for pipeline components.

    Supports SQLite (default) and PostgreSQL (via DATABASE_URL env var).
    Callers never see the difference — same API, same return types.
    """

    _MAX_RETRIES = 2
    _RETRY_DELAY = 2  # seconds

    def __init__(self, db_path: str = _DEFAULT_DB):
        self._database_url = get_config().database_url
        self._is_pg = self._database_url.startswith("postgresql://")
        self.db_path = db_path  # only used for SQLite
        self._conn = None

    def _get_conn(self):
        if self._conn is not None:
            return self._conn

        if self._is_pg:
            import psycopg

            self._conn = psycopg.connect(self._database_url, autocommit=True)
            self._ensure_tables_pg()
        else:
            self._conn = sqlite3.connect(
                self.db_path, timeout=10, check_same_thread=False
            )
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._ensure_tables_sqlite()
        return self._conn

    def _reconnect(self):
        """Close dead connection and open a fresh one."""
        logger.warning("PG connection lost — reconnecting...")
        try:
            if self._conn:
                self._conn.close()
        except Exception as exc:
            logger.debug("Error closing stale connection during reconnect: %s", exc)
        self._conn = None
        return self._get_conn()

    # Cortex-managed tables that live in the cortex schema (PG only)
    _CORTEX_TABLES = frozenset(
        {
            "observations",
            "vjepa_vectors",
            "scene_history",
            "activity_patterns",
            "tracked_entities",
            "scene_profiles",
            "pipeline_state",
            "external_context",
            "stream_sessions",
        }
    )

    def _tbl(self, table: str) -> str:
        """Return schema-qualified table name for PG, plain name for SQLite."""
        if self._is_pg and table in self._CORTEX_TABLES:
            return f"cortex.{table}"
        return table

    def _is_connection_error(self, exc: Exception) -> bool:
        """Return True if the exception indicates a broken PG connection."""
        if not self._is_pg:
            return False
        import psycopg

        if isinstance(exc, psycopg.OperationalError):
            return True
        if isinstance(exc, psycopg.InterfaceError):
            return True
        return False

    def _execute(self, sql: str, params: tuple = ()):
        """Execute SQL with auto-reconnect on PG connection errors."""
        import time as _time

        last_exc = None

        for attempt in range(self._MAX_RETRIES + 1):
            try:
                conn = self._get_conn()
                if self._is_pg:
                    converted = sql.replace("?", "%s")
                    cur = conn.cursor()
                    cur.execute(converted, params)
                    return cur
                else:
                    return conn.execute(sql, params)
            except Exception as exc:
                last_exc = exc
                if self._is_connection_error(exc) and attempt < self._MAX_RETRIES:
                    logger.warning(
                        "PG execute failed (attempt %d/%d): %s",
                        attempt + 1,
                        self._MAX_RETRIES,
                        exc,
                    )
                    _time.sleep(self._RETRY_DELAY * (attempt + 1))
                    try:
                        self._reconnect()
                    except Exception as reconn_exc:
                        logger.warning(
                            "Reconnect failed (attempt %d/%d): %s",
                            attempt + 1,
                            self._MAX_RETRIES,
                            reconn_exc,
                        )
                    continue
                raise
        raise last_exc  # all retries exhausted

    def _upsert(
        self,
        table: str,
        columns: list[str],
        values: tuple,
        conflict_cols: list[str],
        update_cols: list[str] | None = None,
    ):
        """Cross-backend upsert with auto-reconnect."""
        import time as _time

        qualified = self._tbl(table)
        col_list = ", ".join(columns)

        for attempt in range(self._MAX_RETRIES + 1):
            try:
                conn = self._get_conn()
                if self._is_pg:
                    placeholders = ", ".join(["%s"] * len(columns))
                    _update = (
                        update_cols
                        if update_cols is not None
                        else [c for c in columns if c not in conflict_cols]
                    )
                    conflict_list = ", ".join(conflict_cols)
                    if _update:
                        set_clause = ", ".join(f"{c} = EXCLUDED.{c}" for c in _update)
                        sql = f"INSERT INTO {qualified} ({col_list}) VALUES ({placeholders}) ON CONFLICT ({conflict_list}) DO UPDATE SET {set_clause}"
                    else:
                        sql = f"INSERT INTO {qualified} ({col_list}) VALUES ({placeholders}) ON CONFLICT ({conflict_list}) DO NOTHING"
                    cur = conn.cursor()
                    cur.execute(sql, values)
                else:
                    placeholders = ", ".join(["?"] * len(columns))
                    sql = f"INSERT OR REPLACE INTO {table} ({col_list}) VALUES ({placeholders})"
                    conn.execute(sql, values)
                return
            except Exception as exc:
                if self._is_connection_error(exc) and attempt < self._MAX_RETRIES:
                    logger.warning(
                        "PG upsert failed (attempt %d/%d): %s",
                        attempt + 1,
                        self._MAX_RETRIES,
                        exc,
                    )
                    _time.sleep(self._RETRY_DELAY * (attempt + 1))
                    try:
                        self._reconnect()
                    except Exception as reconn_exc:
                        logger.warning(
                            "Reconnect failed (attempt %d/%d): %s",
                            attempt + 1,
                            self._MAX_RETRIES,
                            reconn_exc,
                        )
                    continue
                raise

    def commit(self):
        if not self._conn:
            return
        try:
            self._conn.commit()
        except Exception as exc:
            if self._is_connection_error(exc):
                logger.error("PG commit failed — data may be lost: %s", exc)
                self._reconnect()  # prepare for next operation
                raise  # propagate so caller knows the write was lost
            raise

    def _finish_read(self, cur):
        """Close read cursors and end PG read transactions promptly."""
        try:
            if self._is_pg and self._conn:
                self._conn.rollback()
        finally:
            close = getattr(cur, "close", None)
            if close is not None:
                close()

    def _fetchone(self, cur):
        try:
            return cur.fetchone()
        finally:
            self._finish_read(cur)

    def _fetchall(self, cur):
        try:
            return cur.fetchall()
        finally:
            self._finish_read(cur)

    def close(self):
        if self._conn:
            try:
                self._conn.commit()
            except Exception as exc:
                logger.debug("Error during connection close: %s", exc)
            self._conn.close()
            self._conn = None

    def initialize(self):
        """Eagerly open the connection and ensure stream session schema exists."""
        self._get_conn()
        self._ensure_stream_sessions_table()

    # ── Table creation ──

    def _ensure_tables_sqlite(self):
        """Create tables for SQLite backend."""
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS vjepa_vectors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id TEXT NOT NULL, timestamp TEXT NOT NULL,
                vector BLOB NOT NULL, anomaly_score REAL DEFAULT 0,
                change_score REAL DEFAULT 0, prediction_error REAL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_vjepa_camera_ts ON vjepa_vectors(camera_id, timestamp);
            CREATE TABLE IF NOT EXISTS observations (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                scene_type TEXT DEFAULT '',
                activity_level TEXT DEFAULT '',
                people_count INTEGER DEFAULT 0,
                vehicle_count INTEGER DEFAULT 0,
                trigger_reason TEXT DEFAULT '',
                vjepa_change_score REAL DEFAULT 0,
                severity TEXT DEFAULT 'info',
                frame_path TEXT DEFAULT '',
                entities_json TEXT DEFAULT '{}',
                context_json TEXT DEFAULT '{}',
                hour INTEGER DEFAULT 0,
                dow INTEGER DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_obs_camera_ts ON observations(camera_id, timestamp);
            CREATE INDEX IF NOT EXISTS idx_obs_camera_hour ON observations(camera_id, hour, dow);
            CREATE INDEX IF NOT EXISTS idx_obs_severity ON observations(severity, timestamp);
            CREATE TABLE IF NOT EXISTS scene_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id TEXT NOT NULL, timestamp TEXT NOT NULL,
                hour INTEGER, dow INTEGER, scene_type TEXT, activity_level TEXT, mood TEXT,
                people_count INTEGER DEFAULT 0, vehicle_count INTEGER DEFAULT 0,
                activities_json TEXT DEFAULT '[]', weather TEXT, local_time TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_scene_camera_ts ON scene_history(camera_id, timestamp);
            CREATE TABLE IF NOT EXISTS activity_patterns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id TEXT NOT NULL, activity TEXT NOT NULL,
                times_observed INTEGER DEFAULT 1,
                typical_hours_json TEXT DEFAULT '[]', typical_days_json TEXT DEFAULT '[]',
                first_seen TEXT, last_seen TEXT, UNIQUE(camera_id, activity)
            );
            CREATE TABLE IF NOT EXISTS tracked_entities (
                entity_id TEXT PRIMARY KEY, camera_id TEXT NOT NULL,
                entity_type TEXT, appearance_key TEXT, display_name TEXT, user_label TEXT,
                times_seen INTEGER DEFAULT 0, is_regular INTEGER DEFAULT 0,
                confidence REAL DEFAULT 0, first_seen TEXT, last_seen TEXT,
                spatial_cluster_json TEXT DEFAULT '[0,0]',
                visit_timestamps_json TEXT DEFAULT '[]', notes TEXT DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_entity_camera ON tracked_entities(camera_id);
            CREATE TABLE IF NOT EXISTS scene_profiles (
                camera_id TEXT PRIMARY KEY, entity_type_counts_json TEXT DEFAULT '{}',
                behavior_counts_json TEXT DEFAULT '{}', total_observations INTEGER DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS external_context (
                camera_id TEXT NOT NULL, timestamp TEXT NOT NULL,
                context_type TEXT NOT NULL, data_json TEXT NOT NULL,
                PRIMARY KEY (camera_id, timestamp, context_type)
            );
            CREATE TABLE IF NOT EXISTS pipeline_state (
                camera_id TEXT NOT NULL, key TEXT NOT NULL,
                value_float REAL, value_text TEXT, updated_at TEXT,
                PRIMARY KEY (camera_id, key)
            );
            CREATE TABLE IF NOT EXISTS stream_sessions (
                session_id TEXT PRIMARY KEY,
                provider_type TEXT NOT NULL,
                source_url TEXT NOT NULL,
                state TEXT NOT NULL,
                created_at TEXT NOT NULL,
                activated_at TEXT,
                closed_at TEXT,
                metadata_json TEXT DEFAULT '{}',
                error TEXT,
                retry_count INTEGER DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_stream_sessions_state ON stream_sessions(state);
        """)

    def _ensure_tables_pg(self):
        """Ensure pgvector extension exists. Tables are managed by yoyo-migrations."""
        cur = self._conn.cursor()
        try:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    # ── Helpers ──

    def _ts(self, val) -> str:
        """Normalize timestamp to string (PG returns datetime objects)."""
        if val is None:
            return ""
        if hasattr(val, "isoformat"):
            return val.isoformat()
        return str(val)

    def _json_str(self, val) -> str:
        """Normalize JSON column to string (PG JSONB returns dict/list, SQLite returns str)."""
        if val is None:
            return "{}"
        if isinstance(val, (dict, list)):
            return json.dumps(val)
        return str(val)

    def _json_load(self, val, default):
        """Load JSON from either str (SQLite) or native (PG JSONB)."""
        if val is None:
            return default
        if isinstance(val, (dict, list)):
            return val  # PG JSONB already parsed
        try:
            return json.loads(val)
        except (json.JSONDecodeError, TypeError):
            return default
