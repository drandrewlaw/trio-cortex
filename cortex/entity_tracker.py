"""Entity Identity System — spatial anchoring + stable appearance keys + user labeling.

Makes entities feel "real" instead of generic "black sedan" by combining:
  Layer A: Spatial anchoring — bbox centroid clustering (±50px = ~2m real world)
  Layer B: Stable appearance key — normalized VLM output as identity
  Layer C: User labeling — optional human-assigned names override everything

Matching logic (confidence tiers):
  1. Exact appearance + spatial match → 95%
  2. Appearance-only match → 70%
  3. Spatial-only match with same type → 60%
  4. New entity → 0%

Persisted to memory_store/entities.json alongside semantic/episodic memory.
"""

from __future__ import annotations

import json
import logging
import math
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger("trio.entity_tracker")


@dataclass
class TrackedEntity:
    """A persistent entity tracked across observations."""

    entity_id: str  # "ent_a1b2c3"
    camera_id: str
    entity_type: str  # "vehicle" or "person"
    appearance_key: str  # "black_tesla_model_y_suv"
    user_label: str | None = None  # "MY_CAR" (set by user)
    display_name: str = ""  # user_label or formatted appearance_key
    spatial_cluster: tuple[float, float] = (0.0, 0.0)  # avg centroid (x, y)
    spatial_history: list[tuple[float, float]] = field(default_factory=list)
    first_seen: str = ""  # ISO timestamp
    last_seen: str = ""
    times_seen: int = 0
    is_regular: bool = False  # seen >= 5 times
    visit_timestamps: list[str] = field(default_factory=list)
    confidence: float = 0.0  # last match confidence
    notes: str = ""  # user notes

    def __post_init__(self):
        if not self.display_name:
            self.display_name = self._compute_display_name()

    def _compute_display_name(self) -> str:
        """Compute display name from user_label or appearance_key."""
        if self.user_label:
            return self.user_label
        # Format appearance key: "black_tesla_model_y_suv" → "Black Tesla Model Y SUV"
        return self.appearance_key.replace("_", " ").title()

    def update_display_name(self):
        """Recompute display name (call after setting user_label)."""
        self.display_name = self._compute_display_name()


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Euclidean distance between two 2D points."""
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def normalize_appearance_key(raw_description: str, entity_type: str = "") -> str:
    """Convert VLM output into a stable appearance key.

    Examples:
        "black Tesla Model Y SUV" → "black_tesla_model_y_suv"
        "silver BMW sedan" → "silver_bmw_sedan"
        "person in blue jacket" → "person_blue_jacket"

    Strips filler words like "unknown", "visible", "a", "the", etc.
    """
    text = raw_description.lower().strip()

    # Remove common filler/noise words
    fillers = [
        r"\bunknown\b",
        r"\bvisible\b",
        r"\bno vehicle\b",
        r"\bnot visible\b",
        r"\ba\b",
        r"\ban\b",
        r"\bthe\b",
        r"\bin\b",
        r"\bwith\b",
        r"\bwearing\b",
        r"\bperson\b"
        if entity_type == "person"
        else r"(?!)",  # keep "person" for vehicles
        # Strip action/motion words — these change per frame but identity doesn't
        r"\bmoving\b",
        r"\bdriving\b",
        r"\bparked\b",
        r"\bstopped\b",
        r"\bwaiting\b",
        r"\bidling\b",
        r"\bturning\b",
        r"\bslowly\b",
        r"\bthrough\b",
        r"\balong\b",
        r"\bnear\b",
        r"\bat\b",
        r"\bor\b",
        r"\bon\b",
        r"\bfrom\b",
        r"\bto\b",
        r"\bintersection\b",
        r"\bcrosswalk\b",
        r"\bcurb\b",
        r"\bstreet\b",
        r"\btraffic\b",
        r"\bleft\b",
        r"\bright\b",
        r"\bwalking\b",
        r"\bstanding\b",
        r"\bsitting\b",
        r"\bstationary\b",
        r"\bheading\b",
        # Strip pose/action/location context words — keep only appearance
        r"\bstepping\b",
        r"\bout\b",
        r"\bof\b",
        r"\bdoor\b",
        r"\bside\b",
        r"\bdrivers?\b",
        r"\bpassenger\b",
        r"\bentering\b",
        r"\bexiting\b",
        r"\bcarrying\b",
        r"\bholding\b",
        r"\bpulling\b",
        r"\bpushing\b",
        r"\bcrossing\b",
        r"\bapproaching\b",
        r"\bleaving\b",
        r"\barriving\b",
        r"\bcar\b"
        if entity_type == "person"
        else r"(?!)",  # strip "car" from person keys
        r"\binto\b",
        r"\baway\b",
        r"\btoward\b",
        r"\btowards\b",
        r"\band\b",
        # Strip location/scene context — not part of identity
        r"\bplaza\b",
        r"\bsidewalk\b",
        r"\bparking\b",
        r"\blot\b",
        r"\bentrance\b",
        r"\bbackground\b",
        r"\bforeground\b",
        r"\bframe\b",
        r"\bscene\b",
        r"\bsome\b",
        r"\bvarious\b",
        r"\bmultiple\b",
        r"\bseveral\b",
        r"\bcasual\b",
        r"\battire\b",
        r"\bclothing\b",
        r"\boutfit\b",
        r"\bfar\b",
        r"\bend\b",
        r"\bpast\b",
        r"\bfacing\b",
        r"\bback\b",
        r"\bcamera\b",
        r"\bpartially\b",
        r"\bacross\b",
        r"\bmaneuvering\b",
        r"\bshop\b",
        r"\bstorefront\b",
        r"\broad\b",
    ]
    for filler in fillers:
        text = re.sub(filler, "", text)

    # Collapse whitespace, strip, replace spaces with underscores
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"[^a-z0-9 ]", "", text)  # keep only alphanumeric + space
    text = re.sub(r"\s+", "_", text).strip("_")

    # Prepend entity type for persons if not already present
    if entity_type == "person" and text and not text.startswith("person"):
        text = f"person_{text}"

    # Cap length — appearance keys should be concise (e.g., "white_tesla_model_x_suv")
    parts = text.split("_")
    if len(parts) > 6:
        text = "_".join(parts[:6])

    return text or "unknown"


def extract_type(appearance_key: str) -> str:
    """Extract entity type from appearance key (heuristic)."""
    vehicle_words = {
        "sedan",
        "suv",
        "truck",
        "van",
        "pickup",
        "coupe",
        "hatchback",
        "motorcycle",
        "car",
        "ambulance",
        "bus",
    }
    parts = set(appearance_key.split("_"))
    if parts & vehicle_words:
        return "vehicle"
    if "person" in parts:
        return "person"
    return "unknown"


class EntityTracker:
    """Track entities across observations using spatial + appearance matching.

    Entities are matched across frames/observations to build persistent identity.
    No ML models needed — just position + appearance + user labels.
    """

    # Matching thresholds (pixels on 640x360 frame)
    SPATIAL_MATCH_THRESHOLD = 50  # ~2m real world
    SPATIAL_TIGHT_THRESHOLD = 30  # ~1.2m real world
    MAX_SPATIAL_HISTORY = 50  # recent positions to keep
    MAX_VISIT_TIMESTAMPS = 200  # recent visits to keep
    REGULAR_THRESHOLD = 5  # times_seen to be considered regular

    def __init__(self, memory_dir: str | Path, db=None):
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.db = db  # TrioDB instance (optional, for DB persistence)
        self.entities: dict[str, TrackedEntity] = {}
        self._load()

    # ── Persistence ──────────────────────────────────────────────────────────

    def _load(self):
        """Load tracked entities from DB, fallback to JSON."""
        # Try DB first (uses TrioDB abstraction — works with both SQLite and PG)
        if self.db:
            try:
                entities_data = self.db.get_all_entities()
                for edata in entities_data:
                    spatial = tuple(edata.get("spatial_cluster", [0, 0]))
                    visits = edata.get("visit_timestamps", [])
                    eid = edata["entity_id"]
                    self.entities[eid] = TrackedEntity(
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
                if self.entities:
                    logger.info(
                        "Loaded %d tracked entities from DB", len(self.entities)
                    )
                    return
            except Exception as e:
                logger.debug("DB entity load failed, trying JSON: %s", e)

        # Fallback to JSON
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
                    self.entities[eid] = TrackedEntity(**edata)
                logger.info("Loaded %d tracked entities from JSON", len(self.entities))
            except Exception as e:
                logger.warning("Failed to load entities: %s", e)
                self.entities = {}

    def save(self):
        """Entities are now persisted to DB in real-time by pipeline.
        This is a no-op."""
        pass

    # ── Core matching ────────────────────────────────────────────────────────

    def match_entity(
        self,
        appearance_key: str,
        centroid_xy: tuple[float, float],
        camera_id: str,
    ) -> tuple[TrackedEntity | None, float]:
        """Find the best matching existing entity.

        Returns (entity, confidence) or (None, 0.0) if no match.

        Matching tiers:
          1. Exact appearance + spatial match → 0.95
          2. Appearance-only match → 0.70
          3. Spatial-only match with same type → 0.60
          4. No match → None, 0.0
        """
        candidates = [e for e in self.entities.values() if e.camera_id == camera_id]
        etype = extract_type(appearance_key)

        # Tier 1: Exact appearance + spatial match (95% confidence)
        for e in candidates:
            if e.appearance_key == appearance_key:
                if (
                    _distance(centroid_xy, e.spatial_cluster)
                    < self.SPATIAL_MATCH_THRESHOLD
                ):
                    return e, 0.95

        # Tier 2: Appearance-only match (70% confidence)
        for e in candidates:
            if e.appearance_key == appearance_key:
                return e, 0.70

        # Tier 3: Spatial-only match with same type (60% confidence)
        # Intended for VLM description drift (e.g. "black_sedan" vs "dark_sedan").
        # Requires at least one word overlap in appearance key to avoid
        # merging genuinely different entities that happen to share a position.
        new_words = set(appearance_key.split("_"))
        for e in candidates:
            if e.entity_type == etype and etype != "unknown":
                if (
                    _distance(centroid_xy, e.spatial_cluster)
                    < self.SPATIAL_TIGHT_THRESHOLD
                ):
                    existing_words = set(e.appearance_key.split("_"))
                    overlap = new_words & existing_words
                    # Need at least one meaningful word overlap (not just "person"/"vehicle")
                    meaningful = overlap - {"person", "vehicle", "car", "unknown"}
                    if meaningful:
                        return e, 0.60

        # No match
        return None, 0.0

    def match_or_create(
        self,
        appearance_key: str,
        centroid_xy: tuple[float, float],
        camera_id: str,
        entity_type: str = "",
    ) -> TrackedEntity:
        """Match to an existing entity or create a new one.

        Args:
            appearance_key: Normalized appearance key (e.g. "black_tesla_model_y_suv")
            centroid_xy: Bbox centroid (x, y) in pixel coordinates
            camera_id: Camera ID this detection came from
            entity_type: "vehicle" or "person" (auto-detected if empty)

        Returns:
            The matched or newly created TrackedEntity.
        """
        now = datetime.now(timezone.utc).isoformat()

        if not entity_type:
            entity_type = extract_type(appearance_key)

        matched, confidence = self.match_entity(appearance_key, centroid_xy, camera_id)

        if matched:
            # Update existing entity
            matched.last_seen = now
            matched.times_seen += 1
            matched.confidence = confidence
            matched.is_regular = matched.times_seen >= self.REGULAR_THRESHOLD

            # Update spatial cluster (running average)
            n = min(matched.times_seen, 20)  # weight cap
            cx = (matched.spatial_cluster[0] * (n - 1) + centroid_xy[0]) / n
            cy = (matched.spatial_cluster[1] * (n - 1) + centroid_xy[1]) / n
            matched.spatial_cluster = (cx, cy)

            # Add to spatial history
            matched.spatial_history.append(centroid_xy)
            if len(matched.spatial_history) > self.MAX_SPATIAL_HISTORY:
                matched.spatial_history = matched.spatial_history[
                    -self.MAX_SPATIAL_HISTORY :
                ]

            # Add visit timestamp
            matched.visit_timestamps.append(now)
            if len(matched.visit_timestamps) > self.MAX_VISIT_TIMESTAMPS:
                matched.visit_timestamps = matched.visit_timestamps[
                    -self.MAX_VISIT_TIMESTAMPS :
                ]

            logger.debug(
                "Matched entity %s (%s) conf=%.2f seen=%d",
                matched.entity_id,
                matched.display_name,
                confidence,
                matched.times_seen,
            )
            return matched

        # Create new entity
        eid = f"ent_{uuid.uuid4().hex[:8]}"
        entity = TrackedEntity(
            entity_id=eid,
            camera_id=camera_id,
            entity_type=entity_type,
            appearance_key=appearance_key,
            spatial_cluster=centroid_xy,
            spatial_history=[centroid_xy],
            first_seen=now,
            last_seen=now,
            times_seen=1,
            confidence=0.0,
            visit_timestamps=[now],
        )
        self.entities[eid] = entity
        logger.info(
            "New entity %s: %s (%s) at (%.0f, %.0f)",
            eid,
            entity.display_name,
            entity_type,
            centroid_xy[0],
            centroid_xy[1],
        )
        return entity

    # ── User labeling ────────────────────────────────────────────────────────

    def set_label(
        self, entity_id: str, label: str, notes: str = ""
    ) -> TrackedEntity | None:
        """Set a user label on an entity.

        Args:
            entity_id: The entity ID (e.g. "ent_a1b2c3")
            label: User-assigned name (e.g. "MY_CAR")
            notes: Optional notes (e.g. "Family Tesla")

        Returns:
            The updated entity, or None if not found.
        """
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

    # ── Queries ──────────────────────────────────────────────────────────────

    def get_entities(self, camera_id: str | None = None) -> list[TrackedEntity]:
        """Get all tracked entities, optionally filtered by camera."""
        entities = list(self.entities.values())
        if camera_id:
            entities = [e for e in entities if e.camera_id == camera_id]
        # Sort by last_seen descending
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

    # ── Batch processing (for pipeline integration) ──────────────────────────

    def process_detections(
        self,
        detections: list[dict],
        camera_id: str,
    ) -> list[TrackedEntity]:
        """Process a batch of detections from a single frame.

        Each detection dict should have:
            - "description" or "appearance": raw VLM description
            - "centroid": (x, y) tuple or list
            - "type": "vehicle" or "person" (optional)
            - "bbox": [x1, y1, x2, y2] (optional, centroid computed if missing)

        Returns list of matched/created TrackedEntities.
        """
        results = []
        for det in detections:
            # Get centroid
            centroid = det.get("centroid")
            if not centroid and "bbox" in det:
                bbox = det["bbox"]
                centroid = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
            if not centroid:
                centroid = (0.0, 0.0)
            centroid = tuple(centroid)

            # Get entity type
            etype = det.get("type", det.get("entity_type", ""))

            # Get appearance description
            raw = det.get("description", det.get("appearance", ""))
            if not raw:
                continue

            # Normalize to stable key
            app_key = normalize_appearance_key(raw, etype)
            if app_key == "unknown":
                continue

            entity = self.match_or_create(app_key, centroid, camera_id, etype)
            results.append(entity)

        return results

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
        """Merge entities with similar appearance keys using token Jaccard similarity.

        E.g., "yellow_sedan_taxi" and "yellow_taxi" → merged into the one with more sightings.
        Returns number of merges performed.
        """
        cam_entities = [e for e in self.entities.values() if e.camera_id == camera_id]
        if len(cam_entities) < 2:
            return 0

        def _jaccard(a: str, b: str) -> float:
            sa, sb = set(a.split("_")), set(b.split("_"))
            inter = sa & sb
            union = sa | sb
            return len(inter) / len(union) if union else 0

        merged_ids: set[str] = set()
        merge_count = 0

        for i, ea in enumerate(cam_entities):
            if ea.entity_id in merged_ids:
                continue
            for eb in cam_entities[i + 1 :]:
                if eb.entity_id in merged_ids:
                    continue
                if ea.entity_type != eb.entity_type:
                    continue
                sim = _jaccard(ea.appearance_key, eb.appearance_key)
                if sim >= threshold:
                    # Merge into the one with more sightings
                    keep, remove = (
                        (ea, eb) if ea.times_seen >= eb.times_seen else (eb, ea)
                    )
                    keep.times_seen += remove.times_seen
                    keep.visit_timestamps = sorted(
                        set(keep.visit_timestamps + remove.visit_timestamps)
                    )[-50:]
                    if remove.first_seen < keep.first_seen:
                        keep.first_seen = remove.first_seen
                    if remove.last_seen > keep.last_seen:
                        keep.last_seen = remove.last_seen
                    keep.is_regular = keep.times_seen >= self.REGULAR_THRESHOLD
                    merged_ids.add(remove.entity_id)
                    merge_count += 1
                    logger.info(
                        "Merged entity %s into %s (sim=%.2f, total=%d)",
                        remove.display_name,
                        keep.display_name,
                        sim,
                        keep.times_seen,
                    )

        # Remove merged entities
        for eid in merged_ids:
            self.entities.pop(eid, None)

        return merge_count
