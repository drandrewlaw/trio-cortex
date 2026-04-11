"""EntityTracker — thin facade composing store, matcher, and merger."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from cortex.tracking.matcher import EntityMatcher, normalize_appearance_key
from cortex.tracking.merger import EntityMerger
from cortex.tracking.store import EntityStore
from cortex.tracking.types import TrackedEntity

logger = logging.getLogger("cortex.tracking.entity_tracker")


class EntityTracker:
    """Track entities across observations using spatial + appearance matching.

    Entities are matched across frames/observations to build persistent identity.
    No ML models needed — just position + appearance + user labels.
    """

    def __init__(self, memory_dir: str | Path, db=None):
        self.store = EntityStore(db=db, memory_dir=memory_dir)
        self.matcher = EntityMatcher()
        self.merger = EntityMerger()
        self.entities: dict[str, TrackedEntity] = self.store.load()

    def save(self):
        self.store.save()

    def match_entity(
        self,
        appearance_key: str,
        centroid_xy: tuple[float, float],
        camera_id: str,
    ) -> tuple[TrackedEntity | None, float]:
        return self.matcher.match_entity(
            self.entities, appearance_key, centroid_xy, camera_id
        )

    def match_or_create(
        self,
        appearance_key: str,
        centroid_xy: tuple[float, float],
        camera_id: str,
        entity_type: str = "",
    ) -> TrackedEntity:
        return self.matcher.match_or_create(
            self.entities, appearance_key, centroid_xy, camera_id, entity_type
        )

    def process_detections(
        self,
        detections: list[dict],
        camera_id: str,
    ) -> list[TrackedEntity]:
        """Process a batch of detections from a single frame.

        Each detection dict should have:
            - "description" or "appearance": raw VLM description
            - "centroid": (x, y) tuple or list
            - "type", "vehicle" or "person" (optional)
            - "bbox": [x1, y1, x2, y2] (optional, centroid computed if missing)

        Returns list of matched/created TrackedEntities.
        """
        results = []
        for det in detections:
            centroid = det.get("centroid")
            if not centroid and "bbox" in det:
                bbox = det["bbox"]
                centroid = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
            if not centroid:
                centroid = (0.0, 0.0)
            centroid = tuple(centroid)

            etype = det.get("type", det.get("entity_type", ""))

            raw = det.get("description", det.get("appearance", ""))
            if not raw:
                continue

            app_key = normalize_appearance_key(raw, etype)
            if app_key == "unknown":
                continue

            entity = self.matcher.match_or_create(
                self.entities, app_key, centroid, camera_id, etype
            )
            results.append(entity)

        return results

    def get_entities(self, camera_id: str | None = None) -> list[TrackedEntity]:
        """Get all tracked entities, optionally filtered by camera."""
        entities = list(self.entities.values())
        if camera_id:
            entities = [e for e in entities if e.camera_id == camera_id]
        entities.sort(key=lambda e: e.last_seen, reverse=True)
        return entities

    def get_entity(self, entity_id: str) -> TrackedEntity | None:
        """Get a single entity by ID."""
        return self.entities.get(entity_id)

    def get_regulars(self, camera_id: str) -> list[TrackedEntity]:
        """Get all regular entities (seen >= 5 times) for a camera."""
        return [
            e
            for e in self.entities.values()
            if e.camera_id == camera_id and e.is_regular
        ]

    def get_unknown_at_time(
        self, camera_id: str, hour: int | None = None
    ) -> list[TrackedEntity]:
        """Get entities that are NOT regular — potential unknowns/anomalies.

        If hour is provided, only return entities last seen during that hour.
        """
        unknowns = []
        for e in self.entities.values():
            if e.camera_id != camera_id:
                continue
            if e.is_regular:
                continue
            if hour is not None:
                try:
                    last = datetime.fromisoformat(e.last_seen)
                    if last.hour != hour:
                        continue
                except (ValueError, TypeError):
                    continue
            unknowns.append(e)
        return unknowns

    def set_label(
        self, entity_id: str, label: str, notes: str = ""
    ) -> TrackedEntity | None:
        """Set a user label on an entity."""
        entity = self.entities.get(entity_id)
        if not entity:
            return None

        entity.user_label = label if label else None
        if notes:
            entity.notes = notes
        entity.update_display_name()
        self.save()

        logger.info(
            "Labeled entity %s → %s (notes: %s)", entity_id, entity.display_name, notes
        )
        return entity

    def entity_names_for_description(self, tracked: list[TrackedEntity]) -> str:
        """Generate a human-readable string of entity names for event descriptions.

        Example: "MY_CAR (ent_a1b2c3), Silver Bmw Sedan (ent_b2c3d4)"
        """
        if not tracked:
            return ""
        parts = []
        for e in tracked:
            parts.append(f"{e.display_name} ({e.entity_id})")
        return ", ".join(parts)

    def merge_similar_entities(self, camera_id: str, threshold: float = 0.6) -> int:
        return self.merger.merge_similar_entities(self.entities, camera_id, threshold)
