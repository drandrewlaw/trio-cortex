from __future__ import annotations

import json

from cortex.db.base import TrioDBBase


class EntitiesMixin(TrioDBBase):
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
