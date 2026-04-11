from __future__ import annotations

from datetime import datetime, timezone

from cortex.synthesis.models import DwellRecord


class DwellTracker:
    """Track entity dwell times based on semantic memory observations.

    Uses entity key (e.g. "black sedan") + camera_id to track
    when an entity enters and exits the scene.
    """

    def __init__(self):
        self._active: dict[tuple, DwellRecord] = {}  # (cam, entity_key) → DwellRecord
        self._completed: list[DwellRecord] = []

    def observe(self, camera_id: str, entity_key: str, timestamp: str):
        """Entity seen in frame — update or create dwell record."""
        key = (camera_id, entity_key)
        if key not in self._active:
            self._active[key] = DwellRecord(
                entity_key=entity_key,
                camera_id=camera_id,
                entry_time=timestamp,
                is_active=True,
            )
        # Update last seen
        self._active[key].exit_time = timestamp

    def check_exits(
        self,
        camera_id: str,
        current_entities: set[str],
        timestamp: str,
        timeout_seconds: float = 300,
    ):
        """Check which entities have left (not seen for timeout_seconds)."""
        exits = []
        for key, record in list(self._active.items()):
            if key[0] != camera_id:
                continue
            if key[1] not in current_entities:
                # Entity not in current frame — check if timed out
                try:
                    last_seen = datetime.fromisoformat(
                        record.exit_time or record.entry_time
                    )
                    now = datetime.fromisoformat(timestamp)
                    elapsed = (now - last_seen).total_seconds()
                    if elapsed > timeout_seconds:
                        record.is_active = False
                        entry = datetime.fromisoformat(record.entry_time)
                        record.dwell_seconds = (last_seen - entry).total_seconds()
                        self._completed.append(record)
                        if len(self._completed) > 1000:
                            self._completed = self._completed[-1000:]
                        exits.append(record)
                        del self._active[key]
                except Exception:
                    pass
        return exits

    def get_active_dwells(self, camera_id: str) -> list[DwellRecord]:
        """Get currently active dwell records for a camera."""
        now = datetime.now(timezone.utc)
        result = []
        for key, record in self._active.items():
            if key[0] != camera_id:
                continue
            try:
                entry = datetime.fromisoformat(record.entry_time)
                record.dwell_seconds = (now - entry).total_seconds()
            except Exception:
                pass
            result.append(record)
        return result

    def get_completed_dwells(
        self, camera_id: str | None = None, min_seconds: float = 0
    ) -> list[DwellRecord]:
        if camera_id:
            return [
                d
                for d in self._completed
                if d.camera_id == camera_id and d.dwell_seconds >= min_seconds
            ]
        return [d for d in self._completed if d.dwell_seconds >= min_seconds]
