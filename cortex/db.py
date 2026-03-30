"""Database access layer — abstracts SQLite (dev) / PostgreSQL (prod).

All pipeline data goes through this module instead of direct JSON file I/O.
Designed for easy migration to PostgreSQL + pgvector later.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

import numpy as np

logger = logging.getLogger("trio.db")

# Default DB path (same as events/metrics)
_DEFAULT_DB = str(Path(__file__).resolve().parent.parent.parent / "trio-core" / "data" / "trio_console.db")


class TrioDB:
    """Synchronous database access for pipeline components.

    Currently SQLite. Interface designed so switching to asyncpg/PostgreSQL
    only requires changing the connection layer, not the callers.
    """

    def __init__(self, db_path: str = _DEFAULT_DB):
        self.db_path = db_path
        self._conn: sqlite3.Connection | None = None

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path, timeout=10, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._ensure_tables()
        return self._conn

    def _ensure_tables(self):
        """Create tables if they don't exist."""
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
        """)

    def close(self):
        if self._conn:
            self._conn.close()
            self._conn = None

    # ── V-JEPA Vectors ──

    def save_vjepa_vector(self, camera_id: str, timestamp: str, vector: np.ndarray,
                           anomaly_score: float = 0, change_score: float = 0,
                           prediction_error: float = 0):
        """Store a V-JEPA scene vector (768-dim float32 → binary blob)."""
        conn = self._get_conn()
        blob = vector.astype(np.float32).tobytes()
        conn.execute(
            """INSERT INTO vjepa_vectors (camera_id, timestamp, vector, anomaly_score, change_score, prediction_error)
               VALUES (?,?,?,?,?,?)""",
            (camera_id, timestamp, blob, anomaly_score, change_score, prediction_error))
        conn.commit()

    def get_vjepa_vectors(self, camera_id: str, limit: int = 100) -> list[tuple[str, np.ndarray]]:
        """Get recent V-JEPA vectors for a camera. Returns [(timestamp, vector), ...]."""
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT timestamp, vector FROM vjepa_vectors WHERE camera_id=? ORDER BY timestamp DESC LIMIT ?",
            (camera_id, limit)).fetchall()
        result = []
        for ts, blob in rows:
            vec = np.frombuffer(blob, dtype=np.float32).copy()  # copy: frombuffer returns read-only
            result.append((ts, vec))
        return list(reversed(result))  # chronological order

    def find_similar_vectors(self, camera_id: str, target: np.ndarray,
                              top_k: int = 3, exclude_recent: int = 10) -> list[dict]:
        """Find historical V-JEPA vectors most similar to target (semantic retrieval).

        Future: with pgvector, this becomes a single SQL query with <=> operator.
        """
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

    # ── Observations ──

    def save_observation(self, obs_id: str, timestamp: str, camera_id: str,
                         description: str, scene_type: str, activity_level: str,
                         people_count: int, vehicle_count: int,
                         trigger_reason: str, vjepa_change_score: float,
                         severity: str, frame_path: str,
                         entities_json: str, context_json: str,
                         hour: int, dow: int):
        """Store a unified observation (replaces events + metrics + scene_history)."""
        conn = self._get_conn()
        conn.execute(
            """INSERT OR REPLACE INTO observations
               (id, timestamp, camera_id, description, scene_type, activity_level,
                people_count, vehicle_count, trigger_reason, vjepa_change_score,
                severity, frame_path, entities_json, context_json, hour, dow)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (obs_id, timestamp, camera_id, description, scene_type, activity_level,
             people_count, vehicle_count, trigger_reason, vjepa_change_score,
             severity, frame_path, entities_json, context_json, hour, dow))
        conn.commit()

    def get_observations(self, camera_id: str, limit: int = 50) -> list[dict]:
        """Get recent observations for a camera."""
        conn = self._get_conn()
        rows = conn.execute(
            """SELECT id, timestamp, camera_id, description, scene_type, activity_level,
                      people_count, vehicle_count, trigger_reason, vjepa_change_score,
                      severity, frame_path, entities_json, context_json, hour, dow
               FROM observations WHERE camera_id=? ORDER BY timestamp DESC LIMIT ?""",
            (camera_id, limit)).fetchall()
        return [
            {"id": r[0], "timestamp": r[1], "camera_id": r[2], "description": r[3],
             "scene_type": r[4], "activity_level": r[5], "people_count": r[6],
             "vehicle_count": r[7], "trigger_reason": r[8], "vjepa_change_score": r[9],
             "severity": r[10], "frame_path": r[11], "entities_json": r[12],
             "context_json": r[13], "hour": r[14], "dow": r[15]}
            for r in rows
        ]

    def get_typical_activity_from_observations(self, camera_id: str, hour: int) -> str | None:
        """Get the most common activity level for a camera at a specific hour (from observations)."""
        conn = self._get_conn()
        rows = conn.execute(
            """SELECT activity_level, COUNT(*) as cnt FROM observations
               WHERE camera_id=? AND hour=? AND activity_level != ''
               GROUP BY activity_level ORDER BY cnt DESC LIMIT 1""",
            (camera_id, hour)).fetchall()
        return rows[0][0] if rows else None

    # ── Scene History ──

    def save_scene_snapshot(self, camera_id: str, timestamp: str, hour: int, dow: int,
                             scene_type: str, activity_level: str, mood: str,
                             people_count: int, vehicle_count: int,
                             activities: list[str], weather: str = "", local_time: str = ""):
        """Store a scene state snapshot."""
        conn = self._get_conn()
        conn.execute(
            """INSERT INTO scene_history
               (camera_id, timestamp, hour, dow, scene_type, activity_level, mood,
                people_count, vehicle_count, activities_json, weather, local_time)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (camera_id, timestamp, hour, dow, scene_type, activity_level, mood,
             people_count, vehicle_count, json.dumps(activities), weather, local_time))
        conn.commit()

    def get_typical_activity_level(self, camera_id: str, hour: int) -> str | None:
        """Get the most common activity level for a camera at a specific hour."""
        conn = self._get_conn()
        rows = conn.execute(
            """SELECT activity_level, COUNT(*) as cnt FROM scene_history
               WHERE camera_id=? AND hour=? AND activity_level != ''
               GROUP BY activity_level ORDER BY cnt DESC LIMIT 1""",
            (camera_id, hour)).fetchall()
        return rows[0][0] if rows else None

    def get_scene_history(self, camera_id: str, limit: int = 50) -> list[dict]:
        """Get recent scene snapshots for a camera."""
        conn = self._get_conn()
        rows = conn.execute(
            """SELECT timestamp, hour, dow, scene_type, activity_level, mood,
                      people_count, vehicle_count, activities_json, weather, local_time
               FROM scene_history WHERE camera_id=? ORDER BY timestamp DESC LIMIT ?""",
            (camera_id, limit)).fetchall()
        return [
            {"timestamp": r[0], "hour": r[1], "dow": r[2], "scene_type": r[3],
             "activity_level": r[4], "mood": r[5], "people_count": r[6],
             "vehicle_count": r[7], "activities": json.loads(r[8] or "[]"),
             "weather": r[9], "local_time": r[10]}
            for r in reversed(rows)
        ]

    # ── Activity Patterns ──

    def upsert_activity_pattern(self, camera_id: str, activity: str,
                                  hour: int, dow: int, timestamp: str):
        """Record or update an activity pattern occurrence."""
        conn = self._get_conn()
        existing = conn.execute(
            "SELECT times_observed, typical_hours_json, typical_days_json FROM activity_patterns WHERE camera_id=? AND activity=?",
            (camera_id, activity)).fetchone()

        if existing:
            count = existing[0] + 1
            hours = json.loads(existing[1] or "[]")
            days = json.loads(existing[2] or "[]")
            if hour not in hours:
                hours.append(hour)
            if dow not in days:
                days.append(dow)
            conn.execute(
                "UPDATE activity_patterns SET times_observed=?, typical_hours_json=?, typical_days_json=?, last_seen=? WHERE camera_id=? AND activity=?",
                (count, json.dumps(hours), json.dumps(days), timestamp, camera_id, activity))
        else:
            conn.execute(
                "INSERT INTO activity_patterns (camera_id, activity, times_observed, typical_hours_json, typical_days_json, first_seen, last_seen) VALUES (?,?,?,?,?,?,?)",
                (camera_id, activity, 1, json.dumps([hour]), json.dumps([dow]), timestamp, timestamp))
        conn.commit()

    def get_activity_patterns(self, camera_id: str, limit: int = 20) -> list[dict]:
        """Get top activity patterns for a camera."""
        conn = self._get_conn()
        rows = conn.execute(
            """SELECT activity, times_observed, typical_hours_json, typical_days_json, first_seen, last_seen
               FROM activity_patterns WHERE camera_id=? ORDER BY times_observed DESC LIMIT ?""",
            (camera_id, limit)).fetchall()
        return [
            {"activity": r[0], "times_observed": r[1],
             "typical_hours": json.loads(r[2] or "[]"), "typical_days": json.loads(r[3] or "[]"),
             "first_seen": r[4], "last_seen": r[5]}
            for r in rows
        ]

    # ── Tracked Entities ──

    def save_entity(self, entity_id: str, camera_id: str, entity_type: str,
                     appearance_key: str, display_name: str, times_seen: int,
                     is_regular: bool, confidence: float,
                     first_seen: str, last_seen: str,
                     spatial_cluster: tuple, visit_timestamps: list[str],
                     user_label: str = "", notes: str = ""):
        """Upsert a tracked entity."""
        conn = self._get_conn()
        conn.execute(
            """INSERT OR REPLACE INTO tracked_entities
               (entity_id, camera_id, entity_type, appearance_key, display_name, user_label,
                times_seen, is_regular, confidence, first_seen, last_seen,
                spatial_cluster_json, visit_timestamps_json, notes)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (entity_id, camera_id, entity_type, appearance_key, display_name, user_label,
             times_seen, 1 if is_regular else 0, confidence, first_seen, last_seen,
             json.dumps(list(spatial_cluster)), json.dumps(visit_timestamps[-50:]), notes))
        conn.commit()

    def get_entities(self, camera_id: str) -> list[dict]:
        """Get all tracked entities for a camera."""
        conn = self._get_conn()
        rows = conn.execute(
            """SELECT entity_id, entity_type, appearance_key, display_name, user_label,
                      times_seen, is_regular, confidence, first_seen, last_seen,
                      spatial_cluster_json, visit_timestamps_json
               FROM tracked_entities WHERE camera_id=? ORDER BY times_seen DESC""",
            (camera_id,)).fetchall()
        return [
            {"entity_id": r[0], "entity_type": r[1], "appearance_key": r[2],
             "display_name": r[3], "user_label": r[4], "times_seen": r[5],
             "is_regular": bool(r[6]), "confidence": r[7],
             "first_seen": r[8], "last_seen": r[9],
             "spatial_cluster": json.loads(r[10] or "[0,0]"),
             "visit_timestamps": json.loads(r[11] or "[]")}
            for r in rows
        ]

    def delete_entity(self, entity_id: str, camera_id: str = ""):
        """Remove a tracked entity (used after entity merging)."""
        conn = self._get_conn()
        if camera_id:
            conn.execute("DELETE FROM tracked_entities WHERE entity_id=? AND camera_id=?", (entity_id, camera_id))
        else:
            conn.execute("DELETE FROM tracked_entities WHERE entity_id=?", (entity_id,))
        conn.commit()

    # ── Scene Profiles ──

    def save_scene_profile(self, camera_id: str, entity_type_counts: dict,
                            behavior_counts: dict, total_observations: int):
        """Upsert scene profile."""
        conn = self._get_conn()
        conn.execute(
            "INSERT OR REPLACE INTO scene_profiles (camera_id, entity_type_counts_json, behavior_counts_json, total_observations) VALUES (?,?,?,?)",
            (camera_id, json.dumps(entity_type_counts), json.dumps(behavior_counts), total_observations))
        conn.commit()

    # ── Pipeline State (persistent key-value per camera) ──

    def save_state(self, camera_id: str, key: str, value: float | str):
        """Save a pipeline state value (familiarity, thresholds, etc.)."""
        conn = self._get_conn()
        try:
            fval = float(value)
            conn.execute("INSERT OR REPLACE INTO pipeline_state (camera_id, key, value_float, updated_at) VALUES (?,?,?,datetime('now'))",
                         (camera_id, key, fval))
        except (TypeError, ValueError):
            conn.execute("INSERT OR REPLACE INTO pipeline_state (camera_id, key, value_text, updated_at) VALUES (?,?,?,datetime('now'))",
                         (camera_id, key, str(value)))
        conn.commit()

    def load_state(self, camera_id: str, key: str, default=None):
        """Load a pipeline state value. Always returns float for numeric values."""
        conn = self._get_conn()
        try:
            row = conn.execute("SELECT value_float, value_text FROM pipeline_state WHERE camera_id=? AND key=?",
                               (camera_id, key)).fetchone()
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

    def save_context(self, camera_id: str, timestamp: str, context_type: str, data: dict):
        """Store external context (weather, etc.)."""
        conn = self._get_conn()
        conn.execute(
            "INSERT OR REPLACE INTO external_context (camera_id, timestamp, context_type, data_json) VALUES (?,?,?,?)",
            (camera_id, timestamp, context_type, json.dumps(data)))
        conn.commit()
