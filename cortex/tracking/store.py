"""EntityStore — DB + JSON persistence for tracked entities."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from cortex.tracking.types import TrackedEntity

logger = logging.getLogger("cortex.tracking.store")


class EntityStore:
    """Load and persist tracked entities via DB (primary) or JSON (fallback)."""

    def __init__(self, db=None, memory_dir: str | Path | None = None):
        self.db = db
        self.memory_dir = Path(memory_dir) if memory_dir else Path(".")
        self.memory_dir.mkdir(parents=True, exist_ok=True)

    def load(self) -> dict[str, TrackedEntity]:
        """Load tracked entities from DB, fallback to JSON."""
        entities: dict[str, TrackedEntity] = {}

        if self.db:
            try:
                entities_data = self.db.get_all_entities()
                for edata in entities_data:
                    spatial = tuple(edata.get("spatial_cluster", [0, 0]))
                    visits = edata.get("visit_timestamps", [])
                    eid = edata["entity_id"]
                    entities[eid] = TrackedEntity(
                        entity_id=eid,
                        camera_id=edata.get("camera_id", ""),
                        entity_type=edata.get("entity_type", ""),
                        appearance_key=edata.get("appearance_key", ""),
                        display_name=edata.get("display_name", ""),
                        user_label=edata.get("user_label", ""),
                        times_seen=edata.get("times_seen", 0),
                        is_regular=edata.get("is_regular", False),
                        confidence=edata.get("confidence", 0),
                        first_seen=edata.get("first_seen", ""),
                        last_seen=edata.get("last_seen", ""),
                        spatial_cluster=spatial,
                        visit_timestamps=visits,
                        notes=edata.get("notes", ""),
                    )
                if entities:
                    logger.info("Loaded %d tracked entities from DB", len(entities))
                    return entities
            except Exception as e:
                logger.debug("DB entity load failed, trying JSON: %s", e)

        entities_path = self.memory_dir / "entities.json"
        if entities_path.exists():
            try:
                data = json.loads(entities_path.read_text())
                for eid, edata in data.items():
                    if "spatial_cluster" in edata and isinstance(
                        edata["spatial_cluster"], list
                    ):
                        edata["spatial_cluster"] = tuple(edata["spatial_cluster"])
                    if "spatial_history" in edata:
                        edata["spatial_history"] = [
                            tuple(p) if isinstance(p, list) else p
                            for p in edata["spatial_history"]
                        ]
                    entities[eid] = TrackedEntity(**edata)
                logger.info("Loaded %d tracked entities from JSON", len(entities))
            except Exception as e:
                logger.warning("Failed to load entities: %s", e)

        return entities

    def save(self):
        """Entities are now persisted to DB in real-time by pipeline. No-op."""
        pass
