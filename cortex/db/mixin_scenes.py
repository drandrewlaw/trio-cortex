from __future__ import annotations

import json

from cortex.db.base import TrioDBBase


class ScenesMixin(TrioDBBase):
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
