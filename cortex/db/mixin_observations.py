from __future__ import annotations

from cortex.db.base import TrioDBBase


class ObservationsMixin(TrioDBBase):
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
