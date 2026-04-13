"""Event store for Trio Console — PostgreSQL only.

All data lives in Neon PG (shared with frontend).
Requires DATABASE_URL environment variable.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

logger = logging.getLogger("trio.store")


@dataclass(frozen=True)
class CameraSnapshotRecord:
    jpeg_bytes: bytes
    captured_at: str
    captured_at_epoch: float


def _iso_now_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _iso_from_timestamp(timestamp: float) -> str:
    return (
        datetime.fromtimestamp(timestamp, tz=timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _parse_snapshot_timestamp(value: str | None) -> float | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


class EventStore:
    """Async PG event store for camera events, alerts, chat, and metrics."""

    def __init__(self, frames_dir: str = "data/frames") -> None:
        self.frames_dir = frames_dir
        self._pg_url: str = os.environ.get("DATABASE_URL", "")
        self._pg_pool = None
        self._db = None  # Set to _AsyncPgShim after init for legacy compat

    async def init(self) -> None:
        """Open PG connection pool and ensure tables exist."""
        os.makedirs(self.frames_dir, exist_ok=True)

        if not self._pg_url:
            logger.error("DATABASE_URL not set — EventStore requires PostgreSQL")
            return

        from psycopg_pool import AsyncConnectionPool

        self._pg_pool = AsyncConnectionPool(
            self._pg_url,
            min_size=1,
            max_size=5,
            max_idle=30,  # prune connections idle > 30s (before server idle_session_timeout kills them)
            max_lifetime=300,  # force-refresh after 5min regardless
            timeout=30,  # wait up to 30s to get a connection from pool
            open=False,
        )
        await self._pg_pool.open()
        self._db = _AsyncPgShim(self._pg_pool)
        logger.info("EventStore: PG pool opened")

        # Tables are now managed by migrations:
        # - public tables (cameras, chat_messages, alert_rules, alert_history): frontend migrations
        # - cortex tables (observations, cached_reports, views): yoyo-migrations

    async def close(self) -> None:
        if self._pg_pool:
            await self._pg_pool.close()
            self._pg_pool = None

    def _ensure_pool(self):
        if not self._pg_pool:
            raise RuntimeError("EventStore not initialized — DATABASE_URL required")

    # ── Events (from observations table) ────────────────────────────────

    async def list_events(
        self,
        camera_id: str | None = None,
        start: str | None = None,
        end: str | None = None,
        alert_only: bool = False,
        q: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict:
        self._ensure_pool()
        where: list[str] = []
        params: list = []

        if camera_id:
            where.append("camera_id = %s")
            params.append(camera_id)
        if start:
            where.append("timestamp >= %s::timestamptz")
            params.append(start)
        if end:
            where.append("timestamp <= %s::timestamptz")
            params.append(end)
        if alert_only:
            where.append("severity IN ('high', 'critical')")
        if q:
            where.append("LOWER(description) LIKE %s")
            params.append(f"%{q.lower()}%")

        w = f"WHERE {' AND '.join(where)}" if where else ""

        async with self._pg_pool.connection() as conn:
            row = await (
                await conn.execute(
                    f"SELECT COUNT(*) FROM cortex.observations {w}", params
                )
            ).fetchone()
            total = row[0] if row else 0

            rows = await (
                await conn.execute(
                    f"""SELECT o.id, o.timestamp, o.camera_id, o.description, o.severity,
                           o.people_count, o.vehicle_count, o.entities_json, o.frame_path,
                           COALESCE(c.name, o.camera_id) AS camera_name
                    FROM cortex.observations o LEFT JOIN cameras c ON o.camera_id = c.id
                    {w}
                    ORDER BY o.timestamp DESC LIMIT %s OFFSET %s""",
                    [*params, limit, offset],
                )
            ).fetchall()

        events = [_obs_to_event(r) for r in rows]
        return {"events": events, "total": total}

    async def get_event(self, event_id: str) -> dict | None:
        self._ensure_pool()
        async with self._pg_pool.connection() as conn:
            row = await (
                await conn.execute(
                    """SELECT o.id, o.timestamp, o.camera_id, o.description, o.severity,
                          o.people_count, o.vehicle_count, o.entities_json, o.frame_path,
                          COALESCE(c.name, o.camera_id) AS camera_name
                   FROM cortex.observations o LEFT JOIN cameras c ON o.camera_id = c.id
                   WHERE o.id = %s""",
                    [event_id],
                )
            ).fetchone()
        return _obs_to_event(row) if row else None

    async def insert(self, event: dict) -> str:
        """Insert an observation. Used by pipeline for backward compat."""
        self._ensure_pool()
        event_id = event.get("id") or f"obs_{uuid.uuid4().hex[:12]}"
        ts = event.get("timestamp") or datetime.utcnow().isoformat() + "Z"
        async with self._pg_pool.connection() as conn:
            await conn.execute(
                """INSERT INTO cortex.observations (id, timestamp, camera_id, description, severity, frame_path)
                   VALUES (%s, %s::timestamptz, %s, %s, %s, %s)
                   ON CONFLICT (id) DO NOTHING""",
                [
                    event_id,
                    ts,
                    event.get("camera_id", ""),
                    event.get("description", ""),
                    event.get("severity", "info"),
                    event.get("frame_path", ""),
                ],
            )
        return event_id

    async def summary(
        self,
        camera_id: str | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> dict:
        self._ensure_pool()
        where: list[str] = []
        params: list = []

        if camera_id:
            where.append("camera_id = %s")
            params.append(camera_id)
        if start:
            where.append("timestamp >= %s::timestamptz")
            params.append(start)
        if end:
            where.append("timestamp <= %s::timestamptz")
            params.append(end)

        w = f"WHERE {' AND '.join(where)}" if where else ""

        async with self._pg_pool.connection() as conn:
            row = await (
                await conn.execute(
                    f"""SELECT COUNT(*) as total,
                           SUM(CASE WHEN severity IN ('high','critical') THEN 1 ELSE 0 END) as alerts
                    FROM cortex.observations {w}""",
                    params,
                )
            ).fetchone()
            total_events = row[0] or 0
            total_alerts = int(row[1] or 0)

            rows = await (
                await conn.execute(
                    f"""SELECT to_char(timestamp, 'YYYY-MM-DD"T"HH24') AS hour, COUNT(*) as cnt
                    FROM cortex.observations {w}
                    GROUP BY to_char(timestamp, 'YYYY-MM-DD"T"HH24') ORDER BY hour""",
                    params,
                )
            ).fetchall()
            by_hour = {r[0]: r[1] for r in rows}

            rows = await (
                await conn.execute(
                    f"SELECT camera_id, COUNT(*) FROM cortex.observations {w} GROUP BY camera_id",
                    params,
                )
            ).fetchall()
            by_camera = {r[0]: r[1] for r in rows}

        return {
            "total_events": total_events,
            "total_alerts": total_alerts,
            "by_hour": by_hour,
            "by_camera": by_camera,
        }

    # ── Frames ──────────────────────────────────────────────────────────

    async def save_frame(
        self, event_id: str, camera_id: str, frame_bytes: bytes
    ) -> str:
        cam_dir = os.path.join(self.frames_dir, camera_id)
        os.makedirs(cam_dir, exist_ok=True)
        rel_path = os.path.join(camera_id, f"{event_id}.jpg")
        abs_path = os.path.join(self.frames_dir, rel_path)
        with open(abs_path, "wb") as f:
            f.write(frame_bytes)
        if self._pg_pool:
            async with self._pg_pool.connection() as conn:
                await conn.execute(
                    "UPDATE cortex.observations SET frame_path = %s WHERE id = %s",
                    [rel_path, event_id],
                )
        return rel_path

    async def get_frame_path(self, event_id: str) -> str | None:
        if self._pg_pool:
            async with self._pg_pool.connection() as conn:
                row = await (
                    await conn.execute(
                        "SELECT frame_path FROM cortex.observations WHERE id = %s",
                        [event_id],
                    )
                ).fetchone()
                if row and row[0]:
                    return os.path.abspath(os.path.join(self.frames_dir, row[0]))
        return None

    def _camera_snapshot_paths(self, camera_id: str) -> tuple[str, str]:
        cam_dir = os.path.join(self.frames_dir, camera_id)
        return os.path.join(cam_dir, "latest.jpg"), os.path.join(cam_dir, "latest.json")

    async def save_camera_snapshot(
        self,
        camera_id: str,
        jpeg_bytes: bytes,
        captured_at: str | None = None,
    ) -> str:
        image_path, metadata_path = self._camera_snapshot_paths(camera_id)
        os.makedirs(os.path.dirname(image_path), exist_ok=True)
        captured_at_value = captured_at or _iso_now_utc()

        with open(image_path, "wb") as f:
            f.write(jpeg_bytes)
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump({"captured_at": captured_at_value}, f)

        return image_path

    async def get_camera_snapshot_record(
        self, camera_id: str
    ) -> CameraSnapshotRecord | None:
        image_path, metadata_path = self._camera_snapshot_paths(camera_id)
        if not os.path.isfile(image_path):
            return None
        with open(image_path, "rb") as f:
            jpeg_bytes = f.read()

        captured_at: str | None = None
        if os.path.isfile(metadata_path):
            try:
                with open(metadata_path, encoding="utf-8") as f:
                    metadata = json.load(f)
                value = metadata.get("captured_at")
                if isinstance(value, str) and value:
                    captured_at = value
            except (OSError, json.JSONDecodeError, TypeError):
                logger.warning(
                    "Failed to read snapshot metadata for camera %s",
                    camera_id,
                    exc_info=True,
                )

        fallback_epoch = os.path.getmtime(image_path)
        captured_at_epoch = _parse_snapshot_timestamp(captured_at)
        if captured_at_epoch is None:
            captured_at_epoch = fallback_epoch
            captured_at = _iso_from_timestamp(fallback_epoch)

        return CameraSnapshotRecord(
            jpeg_bytes=jpeg_bytes,
            captured_at=captured_at,
            captured_at_epoch=captured_at_epoch,
        )

    async def get_camera_snapshot(self, camera_id: str) -> bytes | None:
        record = await self.get_camera_snapshot_record(camera_id)
        return record.jpeg_bytes if record is not None else None

    # ── Cameras ─────────────────────────────────────────────────────────

    async def list_cameras(self) -> list[dict]:
        self._ensure_pool()
        cols = [
            "id",
            "name",
            "source_url",
            "watch_condition",
            "intent",
            "intent_config",
            "enabled",
            "created_at",
            "metadata_json",
            "tenant",
        ]
        async with self._pg_pool.connection() as conn:
            rows = await (
                await conn.execute(
                    f"SELECT {', '.join(cols)} FROM cameras ORDER BY created_at DESC"
                )
            ).fetchall()
        return [_row_to_camera(dict(zip(cols, r))) for r in rows]

    async def get_camera(self, camera_id: str) -> dict | None:
        self._ensure_pool()
        cols = [
            "id",
            "name",
            "source_url",
            "watch_condition",
            "intent",
            "intent_config",
            "enabled",
            "created_at",
            "metadata_json",
            "tenant",
        ]
        async with self._pg_pool.connection() as conn:
            row = await (
                await conn.execute(
                    f"SELECT {', '.join(cols)} FROM cameras WHERE id = %s",
                    [camera_id],
                )
            ).fetchone()
        return _row_to_camera(dict(zip(cols, row))) if row else None

    async def create_camera(self, camera: dict) -> tuple[str, bool]:
        """Insert or update a camera. Returns (cam_id, was_created).

        Uses ON CONFLICT DO UPDATE so re-registering an existing camera with the
        same id updates ``name``, ``source_url``, and ``metadata`` (e.g. when a
        relay restarts with changed config).  ``was_created`` is ``True`` when
        the row was freshly inserted and ``False`` when an existing row was
        updated.
        """
        self._ensure_pool()
        cam_id = camera.get("id") or f"cam_{uuid.uuid4().hex[:8]}"
        now = datetime.utcnow().isoformat() + "Z"
        async with self._pg_pool.connection() as conn:
            row = await (
                await conn.execute(
                    """INSERT INTO cameras (id, name, source_url, watch_condition, intent, intent_config,
                                           enabled, created_at, metadata_json, tenant)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT (id) DO UPDATE SET
                           name = EXCLUDED.name,
                           source_url = EXCLUDED.source_url,
                           metadata_json = EXCLUDED.metadata_json
                       RETURNING id, (xmax = 0) AS was_created""",
                    [
                        cam_id,
                        camera.get("name", ""),
                        camera.get("source_url", ""),
                        camera.get("watch_condition", ""),
                        camera.get("intent", ""),
                        json.dumps(camera.get("intent_config", {})),
                        int(
                            bool(camera.get("enabled", True))
                        ),  # cameras.enabled is INTEGER in frontend schema
                        now,
                        json.dumps(camera.get("metadata", {})),
                        camera.get("tenant", ""),
                    ],
                )
            ).fetchone()
        was_created = bool(row[1])
        return cam_id, was_created

    async def update_camera_intent(
        self, cam_id: str, intent: str, intent_config: dict
    ) -> bool:
        self._ensure_pool()
        async with self._pg_pool.connection() as conn:
            result = await conn.execute(
                "UPDATE cameras SET intent = %s, intent_config = %s WHERE id = %s",
                [intent, json.dumps(intent_config), cam_id],
            )
            return result.rowcount > 0

    async def delete_camera(self, cam_id: str) -> bool:
        self._ensure_pool()
        async with self._pg_pool.connection() as conn:
            result = await conn.execute("DELETE FROM cameras WHERE id = %s", [cam_id])
            return result.rowcount > 0

    # ── Chat Messages ───────────────────────────────────────────────────

    async def save_chat_message(
        self,
        tenant: str,
        username: str,
        role: str,
        content: str,
        camera_id: str | None = None,
        metadata: dict | None = None,
    ) -> str:
        self._ensure_pool()
        msg_id = f"msg_{uuid.uuid4().hex[:12]}"
        async with self._pg_pool.connection() as conn:
            await conn.execute(
                """INSERT INTO chat_messages (id, tenant, username, role, content, camera_id, metadata_json)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                [
                    msg_id,
                    tenant,
                    username,
                    role,
                    content,
                    camera_id,
                    json.dumps(metadata or {}),
                ],
            )
        return msg_id

    async def list_chat_messages(self, tenant: str, limit: int = 50) -> list[dict]:
        self._ensure_pool()
        async with self._pg_pool.connection() as conn:
            rows = await (
                await conn.execute(
                    """SELECT id, tenant, username, role, content, timestamp, camera_id
                   FROM chat_messages WHERE tenant = %s
                   ORDER BY timestamp DESC LIMIT %s""",
                    [tenant, limit],
                )
            ).fetchall()
        return [
            {
                "id": r[0],
                "tenant": r[1],
                "username": r[2],
                "role": r[3],
                "content": r[4],
                "timestamp": _ts(r[5]),
                "camera_id": r[6],
            }
            for r in reversed(rows)
        ]

    async def clear_chat_messages(self, tenant: str) -> int:
        self._ensure_pool()
        async with self._pg_pool.connection() as conn:
            result = await conn.execute(
                "DELETE FROM chat_messages WHERE tenant = %s", [tenant]
            )
            return result.rowcount

    # ── Alert Rules ─────────────────────────────────────────────────────

    async def list_alert_rules(self) -> list[dict]:
        self._ensure_pool()
        async with self._pg_pool.connection() as conn:
            rows = await (
                await conn.execute("SELECT * FROM alert_rules ORDER BY created_at DESC")
            ).fetchall()
        return [
            {
                "id": r[0],
                "name": r[1],
                "camera_id": r[2],
                "condition": r[3],
                "channels": r[4]
                if isinstance(r[4], list)
                else json.loads(r[4] or "[]"),
                "cooldown_s": r[5],
                "enabled": bool(r[6]),
                "created_at": _ts(r[7]),
            }
            for r in rows
        ]

    async def create_alert_rule(self, rule: dict) -> str:
        self._ensure_pool()
        rule_id = f"rule_{uuid.uuid4().hex[:12]}"
        async with self._pg_pool.connection() as conn:
            await conn.execute(
                """INSERT INTO alert_rules (id, name, camera_id, condition, channels, cooldown_s, enabled)
                   VALUES (%s, %s, %s, %s, %s, %s, 1)""",
                [
                    rule_id,
                    rule.get("name", ""),
                    rule.get("camera_id"),
                    rule.get("condition", ""),
                    json.dumps(rule.get("channels", [])),
                    rule.get("cooldown_s", 60),
                ],
            )
        return rule_id

    async def delete_alert_rule(self, rule_id: str) -> bool:
        self._ensure_pool()
        async with self._pg_pool.connection() as conn:
            result = await conn.execute(
                "DELETE FROM alert_rules WHERE id = %s", [rule_id]
            )
            return result.rowcount > 0

    # ── Alert History ───────────────────────────────────────────────────

    async def list_alert_history(
        self, rule_id=None, start=None, end=None, limit=50, offset=0
    ) -> dict:
        self._ensure_pool()
        where: list[str] = []
        params: list = []
        if rule_id:
            where.append("rule_id = %s")
            params.append(rule_id)
        if start:
            where.append("triggered_at >= %s::timestamptz")
            params.append(start)
        if end:
            where.append("triggered_at <= %s::timestamptz")
            params.append(end)
        w = f"WHERE {' AND '.join(where)}" if where else ""

        async with self._pg_pool.connection() as conn:
            row = await (
                await conn.execute(f"SELECT COUNT(*) FROM alert_history {w}", params)
            ).fetchone()
            total = row[0] if row else 0

            rows = await (
                await conn.execute(
                    f"""SELECT id, rule_id, event_id, triggered_at, channel, status
                    FROM alert_history {w}
                    ORDER BY triggered_at DESC LIMIT %s OFFSET %s""",
                    [*params, limit, offset],
                )
            ).fetchall()

        items = [
            {
                "id": r[0],
                "rule_id": r[1],
                "event_id": r[2],
                "triggered_at": _ts(r[3]),
                "channel": r[4],
                "status": r[5],
            }
            for r in rows
        ]
        return {"items": items, "total": total}

    async def insert_alert_history(self, entry: dict) -> str:
        self._ensure_pool()
        entry_id = entry.get("id") or f"ah_{uuid.uuid4().hex[:12]}"
        async with self._pg_pool.connection() as conn:
            await conn.execute(
                """INSERT INTO alert_history (id, rule_id, event_id, triggered_at, channel, status)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                [
                    entry_id,
                    entry.get("rule_id", ""),
                    entry.get("event_id", ""),
                    entry.get("triggered_at", datetime.utcnow().isoformat() + "Z"),
                    entry.get("channel", ""),
                    entry.get("status", "sent"),
                ],
            )
        return entry_id

    # ── Metrics (from observations) ─────────────────────────────────────

    async def insert_metric(self, metric: dict) -> str:
        """Insert a metric. Stores in observations with people/vehicle counts."""
        self._ensure_pool()
        metric_id = metric.get("id") or f"met_{uuid.uuid4().hex[:12]}"
        ts = metric.get("timestamp") or datetime.utcnow().isoformat() + "Z"
        camera_id = metric.get("camera_id", "")
        metric_type = metric.get("metric_type", "")
        value = float(metric.get("value", 0))
        people = (
            int(value)
            if metric_type in ("people_in", "people_count", "count_person")
            else 0
        )
        vehicles = int(value) if metric_type in ("vehicle_count", "count_car") else 0

        async with self._pg_pool.connection() as conn:
            await conn.execute(
                """INSERT INTO cortex.observations (id, timestamp, camera_id, description, severity,
                           people_count, vehicle_count)
                   VALUES (%s, %s::timestamptz, %s, %s, 'info', %s, %s)
                   ON CONFLICT (id) DO NOTHING""",
                [
                    metric_id,
                    ts,
                    camera_id,
                    f"[metric] {metric_type}: {value}",
                    people,
                    vehicles,
                ],
            )
        return metric_id

    async def query_metrics(
        self,
        camera_id: str,
        metric_type: str,
        start: str | None = None,
        end: str | None = None,
        granularity: str = "hour",
    ) -> list[dict]:
        """Time-bucketed metrics from observations.

        Maps metric_type to observation columns. Only people_count and
        vehicle_count are stored; other types return the closest match.
        """
        self._ensure_pool()
        trunc = {"minute": "minute", "hour": "hour", "day": "day"}.get(
            granularity, "hour"
        )
        col_map = {
            "vehicle_count": "vehicle_count",
            "count_car": "vehicle_count",
            "people_count": "people_count",
            "people_in": "people_count",
            "count_person": "people_count",
            "people_out": "people_count",
        }
        col = col_map.get(metric_type, "people_count")
        where = ["camera_id = %s"]
        params: list = [camera_id]
        if start:
            where.append("timestamp >= %s::timestamptz")
            params.append(start)
        if end:
            where.append("timestamp <= %s::timestamptz")
            params.append(end)
        w = f"WHERE {' AND '.join(where)}"

        async with self._pg_pool.connection() as conn:
            rows = await (
                await conn.execute(
                    f"""SELECT date_trunc('{trunc}', timestamp) AS bucket,
                           SUM({col}) AS total_value, COUNT(*) AS cnt
                    FROM cortex.observations {w}
                    GROUP BY bucket ORDER BY bucket""",
                    params,
                )
            ).fetchall()
        return [
            {"timestamp": _ts(r[0]), "value": float(r[1] or 0), "count": int(r[2])}
            for r in rows
        ]

    async def latest_metrics(self, camera_id: str) -> dict:
        self._ensure_pool()
        async with self._pg_pool.connection() as conn:
            row = await (
                await conn.execute(
                    """SELECT people_count, vehicle_count, timestamp
                   FROM cortex.observations WHERE camera_id = %s
                   ORDER BY timestamp DESC LIMIT 1""",
                    [camera_id],
                )
            ).fetchone()
        if not row:
            return {}
        return {
            "people_count": row[0] or 0,
            "vehicle_count": row[1] or 0,
            "timestamp": _ts(row[2]),
        }

    async def metrics_summary(self, camera_id: str, start=None, end=None) -> dict:
        self._ensure_pool()
        where = ["camera_id = %s"]
        params: list = [camera_id]
        if start:
            where.append("timestamp >= %s::timestamptz")
            params.append(start)
        if end:
            where.append("timestamp <= %s::timestamptz")
            params.append(end)
        w = f"WHERE {' AND '.join(where)}"

        async with self._pg_pool.connection() as conn:
            row = await (
                await conn.execute(
                    f"""SELECT COALESCE(SUM(people_count), 0), COALESCE(SUM(vehicle_count), 0),
                           COALESCE(AVG(people_count), 0), COUNT(*)
                    FROM cortex.observations {w}""",
                    params,
                )
            ).fetchone()

        return {
            "total_in": int(row[0]),
            "total_out": 0,
            "net_occupancy": int(row[0]),
            "avg_queue": round(float(row[2]), 2),
            "total_vehicles": int(row[1]),
            "total_observations": int(row[3]),
        }

    # ── Reports ─────────────────────────────────────────────────────────

    async def daily_report(self, date_str: str, camera_id: str | None = None) -> dict:
        self._ensure_pool()
        where = ["timestamp >= %s::timestamptz", "timestamp <= %s::timestamptz"]
        params: list = [f"{date_str}T00:00:00Z", f"{date_str}T23:59:59Z"]
        if camera_id:
            where.append("camera_id = %s")
            params.append(camera_id)
        w = f"WHERE {' AND '.join(where)}"

        async with self._pg_pool.connection() as conn:
            row = await (
                await conn.execute(
                    f"""SELECT COUNT(*),
                           SUM(CASE WHEN severity IN ('high','critical') THEN 1 ELSE 0 END)
                    FROM cortex.observations {w}""",
                    params,
                )
            ).fetchone()
            total_events = row[0] or 0
            total_alerts = int(row[1] or 0)

            rows = await (
                await conn.execute(
                    f"""SELECT EXTRACT(HOUR FROM timestamp)::int AS hour,
                           COUNT(*) AS events,
                           SUM(CASE WHEN severity IN ('high','critical') THEN 1 ELSE 0 END) AS alerts
                    FROM cortex.observations {w}
                    GROUP BY EXTRACT(HOUR FROM timestamp)::int ORDER BY hour""",
                    params,
                )
            ).fetchall()
            hourly = [
                {"hour": r[0], "events": int(r[1]), "alerts": int(r[2] or 0)}
                for r in rows
            ]

            rows = await (
                await conn.execute(
                    f"SELECT camera_id, COUNT(*) FROM cortex.observations {w} GROUP BY camera_id",
                    params,
                )
            ).fetchall()
            cameras = [
                {
                    "camera_id": r[0],
                    "camera_name": r[0],
                    "events": int(r[1]),
                    "alerts": 0,
                }
                for r in rows
            ]

            rows = await (
                await conn.execute(
                    f"""SELECT id, timestamp, camera_id, description
                    FROM cortex.observations {w} AND severity IN ('high','critical')
                    ORDER BY timestamp DESC""",
                    params,
                )
            ).fetchall()
            anomalies = [
                {
                    "id": r[0],
                    "timestamp": _ts(r[1]),
                    "camera_id": r[2],
                    "camera_name": r[2],
                    "description": (r[3] or "")[:200],
                }
                for r in rows
            ]

        return {
            "date": date_str,
            "total_events": total_events,
            "total_alerts": total_alerts,
            "hourly": hourly,
            "cameras": cameras,
            "anomalies": anomalies,
        }

    async def trend_report(
        self, from_date: str, to_date: str, camera_id: str | None = None
    ) -> dict:
        self._ensure_pool()
        where = ["timestamp >= %s::timestamptz", "timestamp <= %s::timestamptz"]
        params: list = [f"{from_date}T00:00:00Z", f"{to_date}T23:59:59Z"]
        if camera_id:
            where.append("camera_id = %s")
            params.append(camera_id)
        w = f"WHERE {' AND '.join(where)}"

        async with self._pg_pool.connection() as conn:
            rows = await (
                await conn.execute(
                    f"""SELECT to_char(timestamp, 'YYYY-MM-DD') AS day,
                           COUNT(*) AS events,
                           SUM(CASE WHEN severity IN ('high','critical') THEN 1 ELSE 0 END) AS alerts
                    FROM cortex.observations {w}
                    GROUP BY to_char(timestamp, 'YYYY-MM-DD') ORDER BY day""",
                    params,
                )
            ).fetchall()

        days = [
            {"date": r[0], "events": int(r[1]), "alerts": int(r[2] or 0)} for r in rows
        ]
        return {
            "from_date": from_date,
            "to_date": to_date,
            "days": days,
            "total_events": sum(d["events"] for d in days),
            "total_alerts": sum(d["alerts"] for d in days),
        }

    # ── Cached Reports ──────────────────────────────────────────────────

    async def get_cached_report(
        self, report_type: str, camera_id: str, date: str
    ) -> dict | None:
        self._ensure_pool()
        async with self._pg_pool.connection() as conn:
            row = await (
                await conn.execute(
                    """SELECT report_text, metrics_json, generated_at FROM cortex.cached_reports
                   WHERE report_type = %s AND camera_id = %s AND date = %s""",
                    [report_type, camera_id or "", date],
                )
            ).fetchone()
        if not row:
            return None
        return {
            "report": row[0],
            "metrics_summary": row[1]
            if isinstance(row[1], dict)
            else json.loads(row[1] or "{}"),
            "generated_at": _ts(row[2]),
        }

    async def save_cached_report(
        self,
        report_type: str,
        camera_id: str,
        date: str,
        report_text: str,
        metrics: dict,
    ) -> None:
        self._ensure_pool()
        report_id = f"rpt_{uuid.uuid4().hex[:12]}"
        async with self._pg_pool.connection() as conn:
            await conn.execute(
                "DELETE FROM cortex.cached_reports WHERE report_type = %s AND camera_id = %s AND date = %s",
                [report_type, camera_id or "", date],
            )
            await conn.execute(
                """INSERT INTO cortex.cached_reports (id, report_type, camera_id, date, report_text, metrics_json)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                [
                    report_id,
                    report_type,
                    camera_id or "",
                    date,
                    report_text,
                    json.dumps(metrics),
                ],
            )


# ---------------------------------------------------------------------------
# Legacy compat shim — wraps PG pool to look like aiosqlite connection
# Legacy routers do `await store._db.execute(sql, params)`
# ---------------------------------------------------------------------------


class _AsyncPgShim:
    """Async shim that makes PG pool behave like aiosqlite for legacy routers."""

    def __init__(self, pool):
        self._pool = pool

    def __bool__(self):
        return self._pool is not None

    async def execute(self, sql: str, params=None):
        """Execute SQL with SQLite-style ? placeholders.

        Fetches all rows eagerly so the connection can be returned to the pool.
        """
        from cortex.pg import _convert_placeholders

        sql = _convert_placeholders(sql)
        async with self._pool.connection() as conn:
            cursor = await conn.execute(sql, params or [])
            rows = await cursor.fetchall()
            return _AsyncCursorShim(rows)


class _AsyncCursorShim:
    """Wraps pre-fetched rows to match aiosqlite cursor interface."""

    def __init__(self, rows: list):
        self._rows = rows
        self._idx = 0

    async def fetchall(self):
        return self._rows

    async def fetchone(self):
        if self._idx < len(self._rows):
            row = self._rows[self._idx]
            self._idx += 1
            return row
        return None

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._idx < len(self._rows):
            row = self._rows[self._idx]
            self._idx += 1
            return row
        raise StopAsyncIteration


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ts(val) -> str:
    """Convert a PG timestamp to ISO string."""
    if hasattr(val, "isoformat"):
        return val.isoformat()
    return str(val or "")


def _obs_to_event(row) -> dict:
    """Convert a PG observations row to an event dict."""
    return {
        "id": str(row[0]),
        "timestamp": _ts(row[1]),
        "camera_id": str(row[2]),
        "camera_name": str(row[9]) if len(row) > 9 else str(row[2]),
        "description": str(row[3] or ""),
        "frame_path": str(row[8] or "") if len(row) > 8 else "",
        "alert_triggered": str(row[4] or "") in ("high", "critical"),
        "metadata": {
            "severity": str(row[4] or "info"),
            "people_count": int(row[5] or 0) if len(row) > 5 else 0,
            "vehicle_count": int(row[6] or 0) if len(row) > 6 else 0,
        },
    }


def _row_to_camera(r: dict) -> dict:
    """Convert a PG camera row to a camera dict."""
    return {
        "id": str(r.get("id", "")),
        "name": str(r.get("name", "")),
        "source_url": str(r.get("source_url", "")),
        "watch_condition": str(r.get("watch_condition", "") or ""),
        "intent": str(r.get("intent", "") or ""),
        "intent_config": _safe_json(r.get("intent_config")),
        "enabled": bool(r.get("enabled")),
        "created_at": str(r.get("created_at", "")),
        "metadata": _safe_json(r.get("metadata_json")),
        "tenant": str(r.get("tenant", "") or ""),
    }


def _safe_json(val) -> dict:
    if isinstance(val, dict):
        return val
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return {}
    return {}
