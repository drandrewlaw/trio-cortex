"""Database access layer — abstracts SQLite (dev) / PostgreSQL (prod).

All pipeline data goes through this module instead of direct JSON file I/O.
Set DATABASE_URL=postgresql://user:pass@host:5432/dbname for PostgreSQL.
Without DATABASE_URL, falls back to local SQLite (zero-config dev).
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import uuid
from pathlib import Path

import numpy as np

logger = logging.getLogger("trio.db")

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


class TrioDB:
    """Synchronous database access for pipeline components.

    Supports SQLite (default) and PostgreSQL (via DATABASE_URL env var).
    Callers never see the difference — same API, same return types.
    """

    _MAX_RETRIES = 2
    _RETRY_DELAY = 2  # seconds

    def __init__(self, db_path: str = _DEFAULT_DB):
        self._database_url = os.environ.get("DATABASE_URL", "")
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
        except Exception:
            pass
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
            except Exception:
                pass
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

    # ── V-JEPA Vectors ──

    def save_vjepa_vector(
        self,
        camera_id: str,
        timestamp: str,
        vector: np.ndarray,
        anomaly_score: float = 0,
        change_score: float = 0,
        prediction_error: float = 0,
    ):
        """Store a V-JEPA scene vector."""
        conn = self._get_conn()
        if self._is_pg:
            # pgvector needs '[0.1,0.2,...]' format — no spaces
            vec_str = (
                "[" + ",".join(str(v) for v in vector.astype(np.float32).tolist()) + "]"
            )
            cur = conn.cursor()
            cur.execute(
                """INSERT INTO cortex.vjepa_vectors (camera_id, timestamp, vector, anomaly_score, change_score, prediction_error)
                   VALUES (%s, %s, %s::vector, %s, %s, %s)""",
                (
                    camera_id,
                    timestamp,
                    vec_str,
                    anomaly_score,
                    change_score,
                    prediction_error,
                ),
            )
        else:
            blob = vector.astype(np.float32).tobytes()
            conn.execute(
                f"""INSERT INTO {self._tbl("vjepa_vectors")} (camera_id, timestamp, vector, anomaly_score, change_score, prediction_error)
                   VALUES (?,?,?,?,?,?)""",
                (
                    camera_id,
                    timestamp,
                    blob,
                    anomaly_score,
                    change_score,
                    prediction_error,
                ),
            )
        self.commit()

    def get_vjepa_vectors(
        self, camera_id: str, limit: int = 100
    ) -> list[tuple[str, np.ndarray]]:
        """Get recent V-JEPA vectors for a camera. Returns [(timestamp, vector), ...]."""
        conn = self._get_conn()
        if self._is_pg:
            cur = conn.cursor()
            cur.execute(
                "SELECT timestamp, vector FROM cortex.vjepa_vectors WHERE camera_id=%s ORDER BY timestamp DESC LIMIT %s",
                (camera_id, limit),
            )
            rows = self._fetchall(cur)
            result = []
            for ts, vec_str in rows:
                ts_str = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
                # pgvector returns string like '[0.1,0.2,...]' or list
                if isinstance(vec_str, str):
                    vec_str = vec_str.strip("[]")
                    vec = np.fromstring(vec_str, sep=",", dtype=np.float32)
                elif isinstance(vec_str, (list, tuple)):
                    vec = np.array(vec_str, dtype=np.float32)
                else:
                    vec = np.frombuffer(vec_str, dtype=np.float32).copy()
                result.append((ts_str, vec))
        else:
            rows = conn.execute(
                f"SELECT timestamp, vector FROM {self._tbl('vjepa_vectors')} WHERE camera_id=? ORDER BY timestamp DESC LIMIT ?",
                (camera_id, limit),
            ).fetchall()
            result = []
            for ts, blob in rows:
                vec = np.frombuffer(blob, dtype=np.float32).copy()
                result.append((ts, vec))
        return list(reversed(result))  # chronological order

    def find_similar_vectors(
        self,
        camera_id: str,
        target: np.ndarray,
        top_k: int = 3,
        exclude_recent: int = 10,
    ) -> list[dict]:
        """Find historical V-JEPA vectors most similar to target.

        PostgreSQL: uses pgvector <=> (cosine distance) operator for fast search.
        SQLite: brute-force cosine similarity in Python.
        """
        if self._is_pg:
            return self._find_similar_vectors_pg(
                camera_id, target, top_k, exclude_recent
            )

        # SQLite fallback: brute-force
        history = self.get_vjepa_vectors(camera_id, limit=500)
        if len(history) < exclude_recent + 5:
            return []

        candidates = history[:-exclude_recent] if exclude_recent > 0 else history
        target_norm = np.linalg.norm(target)
        if target_norm < 1e-8:
            return []

        results = []
        for ts, vec in candidates:
            cos_sim = np.dot(target, vec) / (target_norm * np.linalg.norm(vec) + 1e-8)
            results.append({"timestamp": ts, "similarity": round(float(cos_sim), 4)})

        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]

    def _find_similar_vectors_pg(
        self, camera_id: str, target: np.ndarray, top_k: int, exclude_recent: int
    ) -> list[dict]:
        """pgvector cosine similarity search — single SQL query, uses HNSW index."""
        conn = self._get_conn()
        # pgvector needs '[0.1,0.2,...]' format — no spaces after commas
        vec_str = (
            "[" + ",".join(str(v) for v in target.astype(np.float32).tolist()) + "]"
        )
        cur = conn.cursor()
        # Exclude most recent N vectors, find top_k by cosine similarity
        # cosine distance = 1 - cosine_similarity, so lower <=> = more similar
        cur.execute(
            """
            SELECT timestamp, 1 - (vector <=> %s::vector) as similarity
            FROM cortex.vjepa_vectors
            WHERE camera_id = %s
              AND id NOT IN (
                  SELECT id FROM cortex.vjepa_vectors WHERE camera_id = %s
                  ORDER BY timestamp DESC LIMIT %s
              )
            ORDER BY vector <=> %s::vector
            LIMIT %s
        """,
            (vec_str, camera_id, camera_id, exclude_recent, vec_str, top_k),
        )
        rows = self._fetchall(cur)
        return [
            {
                "timestamp": r[0].isoformat()
                if hasattr(r[0], "isoformat")
                else str(r[0]),
                "similarity": round(float(r[1]), 4),
            }
            for r in rows
        ]

    # ── Observations ──

    def save_observation(
        self,
        obs_id: str,
        timestamp: str,
        camera_id: str,
        description: str,
        scene_type: str,
        activity_level: str,
        people_count: int,
        vehicle_count: int,
        trigger_reason: str,
        vjepa_change_score: float,
        severity: str,
        frame_path: str,
        entities_json: str,
        context_json: str,
        hour: int,
        dow: int,
    ):
        """Store a unified observation (replaces events + metrics + scene_history)."""
        cols = [
            "id",
            "timestamp",
            "camera_id",
            "description",
            "scene_type",
            "activity_level",
            "people_count",
            "vehicle_count",
            "trigger_reason",
            "vjepa_change_score",
            "severity",
            "frame_path",
            "entities_json",
            "context_json",
            "hour",
            "dow",
        ]
        vals = (
            obs_id,
            timestamp,
            camera_id,
            description,
            scene_type,
            activity_level,
            people_count,
            vehicle_count,
            trigger_reason,
            vjepa_change_score,
            severity,
            frame_path,
            entities_json,
            context_json,
            hour,
            dow,
        )
        self._upsert("observations", cols, vals, conflict_cols=["id"])
        self.commit()

    def get_observations(self, camera_id: str, limit: int = 50) -> list[dict]:
        """Get recent observations for a camera."""
        cur = self._execute(
            f"""SELECT id, timestamp, camera_id, description, scene_type, activity_level,
                      people_count, vehicle_count, trigger_reason, vjepa_change_score,
                      severity, frame_path, entities_json, context_json, hour, dow
               FROM {self._tbl("observations")} WHERE camera_id=? ORDER BY timestamp DESC LIMIT ?""",
            (camera_id, limit),
        )
        rows = self._fetchall(cur)
        return [
            {
                "id": r[0],
                "timestamp": self._ts(r[1]),
                "camera_id": r[2],
                "description": r[3],
                "scene_type": r[4],
                "activity_level": r[5],
                "people_count": r[6],
                "vehicle_count": r[7],
                "trigger_reason": r[8],
                "vjepa_change_score": r[9],
                "severity": r[10],
                "frame_path": r[11],
                "entities_json": self._json_str(r[12]),
                "context_json": self._json_str(r[13]),
                "hour": r[14],
                "dow": r[15],
            }
            for r in rows
        ]

    def get_typical_activity_from_observations(
        self, camera_id: str, hour: int
    ) -> str | None:
        """Get the most common activity level for a camera at a specific hour (from observations)."""
        cur = self._execute(
            f"""SELECT activity_level, COUNT(*) as cnt FROM {self._tbl("observations")}
               WHERE camera_id=? AND hour=? AND activity_level != ''
               GROUP BY activity_level ORDER BY cnt DESC LIMIT 1""",
            (camera_id, hour),
        )
        rows = self._fetchall(cur)
        return rows[0][0] if rows else None

    # ── Scene History ──

    def save_scene_snapshot(
        self,
        camera_id: str,
        timestamp: str,
        hour: int,
        dow: int,
        scene_type: str,
        activity_level: str,
        mood: str,
        people_count: int,
        vehicle_count: int,
        activities: list[str],
        weather: str = "",
        local_time: str = "",
    ):
        """Store a scene state snapshot."""
        self._execute(
            f"""INSERT INTO {self._tbl("scene_history")}
               (camera_id, timestamp, hour, dow, scene_type, activity_level, mood,
                people_count, vehicle_count, activities_json, weather, local_time)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                camera_id,
                timestamp,
                hour,
                dow,
                scene_type,
                activity_level,
                mood,
                people_count,
                vehicle_count,
                json.dumps(activities),
                weather,
                local_time,
            ),
        )
        self.commit()

    def get_typical_activity_level(self, camera_id: str, hour: int) -> str | None:
        """Get the most common activity level for a camera at a specific hour."""
        cur = self._execute(
            f"""SELECT activity_level, COUNT(*) as cnt FROM {self._tbl("scene_history")}
               WHERE camera_id=? AND hour=? AND activity_level != ''
               GROUP BY activity_level ORDER BY cnt DESC LIMIT 1""",
            (camera_id, hour),
        )
        rows = self._fetchall(cur)
        return rows[0][0] if rows else None

    def get_scene_history(self, camera_id: str, limit: int = 50) -> list[dict]:
        """Get recent scene snapshots for a camera."""
        cur = self._execute(
            f"""SELECT timestamp, hour, dow, scene_type, activity_level, mood,
                      people_count, vehicle_count, activities_json, weather, local_time
               FROM {self._tbl("scene_history")} WHERE camera_id=? ORDER BY timestamp DESC LIMIT ?""",
            (camera_id, limit),
        )
        rows = self._fetchall(cur)
        return [
            {
                "timestamp": self._ts(r[0]),
                "hour": r[1],
                "dow": r[2],
                "scene_type": r[3],
                "activity_level": r[4],
                "mood": r[5],
                "people_count": r[6],
                "vehicle_count": r[7],
                "activities": self._json_load(r[8], []),
                "weather": r[9],
                "local_time": r[10],
            }
            for r in reversed(rows)
        ]

    # ── Activity Patterns ──

    def upsert_activity_pattern(
        self, camera_id: str, activity: str, hour: int, dow: int, timestamp: str
    ):
        """Record or update an activity pattern occurrence."""
        cur = self._execute(
            f"SELECT times_observed, typical_hours_json, typical_days_json FROM {self._tbl('activity_patterns')} WHERE camera_id=? AND activity=?",
            (camera_id, activity),
        )
        existing = self._fetchone(cur)

        if existing:
            count = existing[0] + 1
            hours = self._json_load(existing[1], [])
            days = self._json_load(existing[2], [])
            if hour not in hours:
                hours.append(hour)
            if dow not in days:
                days.append(dow)
            self._execute(
                f"UPDATE {self._tbl('activity_patterns')} SET times_observed=?, typical_hours_json=?, typical_days_json=?, last_seen=? WHERE camera_id=? AND activity=?",
                (
                    count,
                    json.dumps(hours),
                    json.dumps(days),
                    timestamp,
                    camera_id,
                    activity,
                ),
            )
        else:
            self._execute(
                f"INSERT INTO {self._tbl('activity_patterns')} (camera_id, activity, times_observed, typical_hours_json, typical_days_json, first_seen, last_seen) VALUES (?,?,?,?,?,?,?)",
                (
                    camera_id,
                    activity,
                    1,
                    json.dumps([hour]),
                    json.dumps([dow]),
                    timestamp,
                    timestamp,
                ),
            )
        self.commit()

    def get_activity_patterns(self, camera_id: str, limit: int = 20) -> list[dict]:
        """Get top activity patterns for a camera."""
        cur = self._execute(
            f"""SELECT activity, times_observed, typical_hours_json, typical_days_json, first_seen, last_seen
               FROM {self._tbl("activity_patterns")} WHERE camera_id=? ORDER BY times_observed DESC LIMIT ?""",
            (camera_id, limit),
        )
        rows = self._fetchall(cur)
        return [
            {
                "activity": r[0],
                "times_observed": r[1],
                "typical_hours": self._json_load(r[2], []),
                "typical_days": self._json_load(r[3], []),
                "first_seen": self._ts(r[4]),
                "last_seen": self._ts(r[5]),
            }
            for r in rows
        ]

    # ── Tracked Entities ──

    def save_entity(
        self,
        entity_id: str,
        camera_id: str,
        entity_type: str,
        appearance_key: str,
        display_name: str,
        times_seen: int,
        is_regular: bool,
        confidence: float,
        first_seen: str,
        last_seen: str,
        spatial_cluster: tuple,
        visit_timestamps: list[str],
        user_label: str = "",
        notes: str = "",
    ):
        """Upsert a tracked entity."""
        cols = [
            "entity_id",
            "camera_id",
            "entity_type",
            "appearance_key",
            "display_name",
            "user_label",
            "times_seen",
            "is_regular",
            "confidence",
            "first_seen",
            "last_seen",
            "spatial_cluster_json",
            "visit_timestamps_json",
            "notes",
        ]
        vals = (
            entity_id,
            camera_id,
            entity_type,
            appearance_key,
            display_name,
            user_label,
            times_seen,
            1 if is_regular else 0,
            confidence,
            first_seen,
            last_seen,
            json.dumps(list(spatial_cluster)),
            json.dumps(visit_timestamps[-50:]),
            notes,
        )
        self._upsert("tracked_entities", cols, vals, conflict_cols=["entity_id"])
        self.commit()

    def get_entities(self, camera_id: str) -> list[dict]:
        """Get all tracked entities for a camera."""
        cur = self._execute(
            f"""SELECT entity_id, entity_type, appearance_key, display_name, user_label,
                      times_seen, is_regular, confidence, first_seen, last_seen,
                      spatial_cluster_json, visit_timestamps_json
               FROM {self._tbl("tracked_entities")} WHERE camera_id=? ORDER BY times_seen DESC""",
            (camera_id,),
        )
        rows = self._fetchall(cur)
        return [
            {
                "entity_id": r[0],
                "entity_type": r[1],
                "appearance_key": r[2],
                "display_name": r[3],
                "user_label": r[4],
                "times_seen": r[5],
                "is_regular": bool(r[6]),
                "confidence": r[7],
                "first_seen": self._ts(r[8]),
                "last_seen": self._ts(r[9]),
                "spatial_cluster": self._json_load(r[10], [0, 0]),
                "visit_timestamps": self._json_load(r[11], []),
            }
            for r in rows
        ]

    def get_all_entities(self) -> list[dict]:
        """Get all tracked entities across all cameras (used by EntityTracker._load)."""
        cur = self._execute(
            f"""SELECT entity_id, camera_id, entity_type, appearance_key, display_name, user_label,
                      times_seen, is_regular, confidence, first_seen, last_seen,
                      spatial_cluster_json, visit_timestamps_json, notes
               FROM {self._tbl("tracked_entities")} ORDER BY times_seen DESC"""
        )
        rows = self._fetchall(cur)
        return [
            {
                "entity_id": r[0],
                "camera_id": r[1],
                "entity_type": r[2],
                "appearance_key": r[3],
                "display_name": r[4],
                "user_label": r[5],
                "times_seen": r[6],
                "is_regular": bool(r[7]),
                "confidence": r[8],
                "first_seen": self._ts(r[9]),
                "last_seen": self._ts(r[10]),
                "spatial_cluster": self._json_load(r[11], [0, 0]),
                "visit_timestamps": self._json_load(r[12], []),
                "notes": r[13] or "",
            }
            for r in rows
        ]

    def delete_entity(self, entity_id: str, camera_id: str = ""):
        """Remove a tracked entity (used after entity merging)."""
        if camera_id:
            self._execute(
                f"DELETE FROM {self._tbl('tracked_entities')} WHERE entity_id=? AND camera_id=?",
                (entity_id, camera_id),
            )
        else:
            self._execute(
                f"DELETE FROM {self._tbl('tracked_entities')} WHERE entity_id=?",
                (entity_id,),
            )
        self.commit()

    # ── Scene Profiles ──

    def save_scene_profile(
        self,
        camera_id: str,
        entity_type_counts: dict,
        behavior_counts: dict,
        total_observations: int,
    ):
        """Upsert scene profile."""
        cols = [
            "camera_id",
            "entity_type_counts_json",
            "behavior_counts_json",
            "total_observations",
        ]
        vals = (
            camera_id,
            json.dumps(entity_type_counts),
            json.dumps(behavior_counts),
            total_observations,
        )
        self._upsert("scene_profiles", cols, vals, conflict_cols=["camera_id"])
        self.commit()

    # ── Pipeline State (persistent key-value per camera) ──

    def save_state(self, camera_id: str, key: str, value: float | str):
        """Save a pipeline state value (familiarity, thresholds, etc.)."""
        now_expr = "NOW()" if self._is_pg else "datetime('now')"
        try:
            fval = float(value)
            if self._is_pg:
                cur = self._get_conn().cursor()
                cur.execute(
                    f"INSERT INTO cortex.pipeline_state (camera_id, key, value_float, value_text, updated_at) VALUES (%s, %s, %s, NULL, {now_expr}) "
                    f"ON CONFLICT (camera_id, key) DO UPDATE SET value_float = EXCLUDED.value_float, value_text = NULL, updated_at = {now_expr}",
                    (camera_id, key, fval),
                )
            else:
                self._get_conn().execute(
                    f"INSERT OR REPLACE INTO {self._tbl('pipeline_state')} (camera_id, key, value_float, updated_at) VALUES (?,?,?,{now_expr})",
                    (camera_id, key, fval),
                )
        except (TypeError, ValueError):
            if self._is_pg:
                cur = self._get_conn().cursor()
                cur.execute(
                    f"INSERT INTO cortex.pipeline_state (camera_id, key, value_float, value_text, updated_at) VALUES (%s, %s, NULL, %s, {now_expr}) "
                    f"ON CONFLICT (camera_id, key) DO UPDATE SET value_float = NULL, value_text = EXCLUDED.value_text, updated_at = {now_expr}",
                    (camera_id, key, str(value)),
                )
            else:
                self._get_conn().execute(
                    f"INSERT OR REPLACE INTO {self._tbl('pipeline_state')} (camera_id, key, value_text, updated_at) VALUES (?,?,?,{now_expr})",
                    (camera_id, key, str(value)),
                )
        self.commit()

    def load_state(self, camera_id: str, key: str, default=None):
        """Load a pipeline state value. Always returns float for numeric values."""
        try:
            cur = self._execute(
                f"SELECT value_float, value_text FROM {self._tbl('pipeline_state')} WHERE camera_id=? AND key=?",
                (camera_id, key),
            )
            row = self._fetchone(cur)
            if row:
                if row[0] is not None:
                    return float(row[0])
                if row[1] is not None:
                    try:
                        return float(row[1])
                    except (TypeError, ValueError):
                        return row[1]
        except Exception as e:
            logger.warning("load_state error (%s/%s): %s", camera_id, key, e)
        return default

    # ── External Context ──

    def save_context(
        self, camera_id: str, timestamp: str, context_type: str, data: dict
    ):
        """Store external context (weather, etc.)."""
        cols = ["camera_id", "timestamp", "context_type", "data_json"]
        vals = (camera_id, timestamp, context_type, json.dumps(data))
        self._upsert(
            "external_context",
            cols,
            vals,
            conflict_cols=["camera_id", "timestamp", "context_type"],
        )
        self.commit()

    # ── Stream Sessions ──

    def _stream_session_row(self, row) -> dict:
        return {
            "session_id": row[0],
            "provider_type": row[1],
            "source_url": row[2],
            "state": row[3],
            "created_at": self._ts(row[4]),
            "activated_at": self._ts(row[5]),
            "closed_at": self._ts(row[6]),
            "metadata": self._json_load(row[7], {}),
            "error": row[8],
            "retry_count": row[9] or 0,
        }

    def _save_stream_session_sync(self, session) -> None:
        cols = [
            "session_id",
            "provider_type",
            "source_url",
            "state",
            "created_at",
            "activated_at",
            "closed_at",
            "metadata_json",
            "error",
            "retry_count",
        ]
        vals = (
            session.session_id,
            session.provider_type.value,
            session.source_url,
            session.state.value,
            self._ts(session.created_at),
            self._ts(session.activated_at) or None,
            self._ts(session.closed_at) or None,
            json.dumps(session.metadata),
            session.error,
            session.retry_count,
        )
        self._upsert("stream_sessions", cols, vals, conflict_cols=["session_id"])
        self.commit()

    async def save_stream_session(self, session) -> None:
        import asyncio

        await asyncio.to_thread(self._save_stream_session_sync, session)

    def _update_stream_session_state_sync(
        self, session_id: str, state: str, error: str | None = None, closed_at=None
    ) -> None:
        self._execute(
            f"UPDATE {self._tbl('stream_sessions')} SET state=?, error=?, closed_at=? WHERE session_id=?",
            (state, error, self._ts(closed_at) or None, session_id),
        )
        self.commit()

    async def update_stream_session_state(
        self, session_id: str, state: str, error: str | None = None, closed_at=None
    ) -> None:
        import asyncio

        await asyncio.to_thread(
            self._update_stream_session_state_sync, session_id, state, error, closed_at
        )

    async def get_active_stream_sessions(self) -> list[dict]:
        import asyncio

        return await asyncio.to_thread(self._get_active_stream_sessions_sync)

    def _get_active_stream_sessions_sync(self) -> list[dict]:
        cur = self._execute(
            f"""SELECT session_id, provider_type, source_url, state, created_at, activated_at,
                      closed_at, metadata_json, error, retry_count
               FROM {self._tbl("stream_sessions")} WHERE state NOT IN ('closed', 'draining')
               ORDER BY created_at ASC"""
        )
        return [self._stream_session_row(row) for row in self._fetchall(cur)]

    def _delete_stream_session_sync(self, session_id: str) -> None:
        self._execute(
            f"DELETE FROM {self._tbl('stream_sessions')} WHERE session_id=?",
            (session_id,),
        )
        self.commit()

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

    # ── Stream session persistence ────────────────────────────────────────

    def _ensure_stream_sessions_table(self):
        """Ensure stream_sessions table exists. PG tables managed by yoyo-migrations."""
        if self._is_pg:
            return  # Managed by yoyo-migrations
        self._execute("""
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
            )
        """)
        self.commit()

    async def save_stream_session(self, session) -> None:
        """Persist a StreamSession to the database."""
        self._ensure_stream_sessions_table()
        self._upsert(
            "stream_sessions",
            [
                "session_id",
                "provider_type",
                "source_url",
                "state",
                "created_at",
                "activated_at",
                "closed_at",
                "metadata_json",
                "error",
                "retry_count",
            ],
            (
                session.session_id,
                session.provider_type.value
                if hasattr(session.provider_type, "value")
                else str(session.provider_type),
                session.source_url,
                session.state.value
                if hasattr(session.state, "value")
                else str(session.state),
                self._ts(session.created_at),
                self._ts(session.activated_at) or None,
                self._ts(session.closed_at) or None,
                json.dumps(session.metadata) if session.metadata else "{}",
                session.error,
                session.retry_count,
            ),
            conflict_cols=["session_id"],
        )
        self.commit()

    def _save_stream_session_sync(self, session) -> None:
        """Synchronous wrapper for save_stream_session."""
        import asyncio

        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(self.save_stream_session(session))
        finally:
            loop.close()

    async def get_stream_session(self, session_id: str) -> dict | None:
        """Get a single stream session record."""
        self._ensure_stream_sessions_table()
        cur = self._execute(
            f"SELECT * FROM {self._tbl('stream_sessions')} WHERE session_id = ?",
            (session_id,),
        )
        rows = self._fetchall(cur)
        if not rows:
            return None
        return self._stream_session_row(rows[0])

    async def get_active_stream_sessions(self) -> list[dict]:
        """Get all non-closed/non-draining sessions."""
        self._ensure_stream_sessions_table()
        cur = self._execute(
            f"SELECT * FROM {self._tbl('stream_sessions')} WHERE state NOT IN (?, ?)",
            ("closed", "draining"),
        )
        rows = self._fetchall(cur)
        return [self._stream_session_row(r) for r in rows]

    async def update_stream_session_state(
        self,
        session_id: str,
        state: str,
        error: str | None = None,
        closed_at=None,
    ) -> None:
        """Update just the state of a session."""
        self._ensure_stream_sessions_table()
        if closed_at is not None:
            self._execute(
                f"UPDATE {self._tbl('stream_sessions')} SET state = ?, error = ?, closed_at = ? WHERE session_id = ?",
                (state, error, self._ts(closed_at), session_id),
            )
        else:
            self._execute(
                f"UPDATE {self._tbl('stream_sessions')} SET state = ?, error = ? WHERE session_id = ?",
                (state, error, session_id),
            )
        self.commit()

    def _update_stream_session_state_sync(
        self,
        session_id: str,
        state: str,
        error: str | None = None,
        closed_at=None,
    ) -> None:
        """Synchronous wrapper for update_stream_session_state."""
        import asyncio

        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(
                self.update_stream_session_state(
                    session_id,
                    state,
                    error=error,
                    closed_at=closed_at,
                )
            )
        finally:
            loop.close()

    async def delete_stream_session(self, session_id: str) -> None:
        """Hard delete a session record."""
        self._ensure_stream_sessions_table()
        self._execute(
            f"DELETE FROM {self._tbl('stream_sessions')} WHERE session_id = ?",
            (session_id,),
        )
        self.commit()

    def _stream_session_row(self, row) -> dict:
        """Convert a DB row to a dict."""
        if isinstance(row, dict):
            d = dict(row)
        else:
            d = {
                "session_id": row[0],
                "provider_type": row[1],
                "source_url": row[2],
                "state": row[3],
                "created_at": row[4],
                "activated_at": row[5],
                "closed_at": row[6],
                "metadata_json": row[7],
                "error": row[8],
                "retry_count": row[9],
            }
        d["metadata"] = self._json_load(d.get("metadata_json", "{}"), {})
        return d

    # ── Alert Rules (sync, for pipeline use) ─────────────────────────────

    def list_enabled_alert_rules(self, camera_id: str | None = None) -> list[dict]:
        """Get enabled alert rules matching a camera (or global rules with camera_id IS NULL)."""
        if camera_id:
            cur = self._execute(
                "SELECT id, name, camera_id, condition, channels, cooldown_s "
                "FROM alert_rules WHERE enabled = true AND (camera_id IS NULL OR camera_id = ?)",
                (camera_id,),
            )
        else:
            cur = self._execute(
                "SELECT id, name, camera_id, condition, channels, cooldown_s "
                "FROM alert_rules WHERE enabled = true"
            )
        rows = cur.fetchall()
        self._finish_read(cur)
        result = []
        for r in rows:
            channels = r[4]
            if isinstance(channels, str):
                channels = self._json_load(channels, [])
            elif channels is None:
                channels = []
            result.append(
                {
                    "id": r[0],
                    "name": r[1],
                    "camera_id": r[2],
                    "condition": r[3],
                    "channels": channels,
                    "cooldown_s": r[5] or 60,
                }
            )
        return result

    def insert_alert_history(
        self, rule_id: str, event_id: str, channel: str, status: str = "sent"
    ) -> str:
        """Record an alert trigger in alert_history."""
        entry_id = f"ah_{uuid.uuid4().hex[:12]}"
        now_expr = "NOW()" if self._is_pg else "datetime('now')"
        self._execute(
            f"INSERT INTO alert_history (id, rule_id, event_id, triggered_at, channel, status) "
            f"VALUES (?, ?, ?, {now_expr}, ?, ?)",
            (entry_id, rule_id, event_id, channel, status),
        )
        self.commit()
        return entry_id

    def get_recent_alert_count(self, rule_id: str, seconds: int = 60) -> int:
        """Count recent alert triggers for cooldown check."""
        if self._is_pg:
            cur = self._execute(
                "SELECT COUNT(*) FROM alert_history "
                "WHERE rule_id = ? AND triggered_at > NOW() - interval '1 second' * ?",
                (rule_id, seconds),
            )
        else:
            cur = self._execute(
                "SELECT COUNT(*) FROM alert_history "
                "WHERE rule_id = ? AND triggered_at > datetime('now', ?)",
                (rule_id, f"-{seconds} seconds"),
            )
        row = cur.fetchone()
        self._finish_read(cur)
        return row[0] if row else 0
