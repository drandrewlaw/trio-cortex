"""EntityMatcher — 3-tier matching and entity creation."""

from __future__ import annotations

import logging
import re
import uuid
from datetime import datetime, timezone

from cortex.tracking.types import TrackedEntity, _distance

logger = logging.getLogger("cortex.tracking.matcher")


def normalize_appearance_key(raw_description: str, entity_type: str = "") -> str:
    """Convert VLM output into a stable appearance key.

    Examples:
        "black Tesla Model Y SUV" → "black_tesla_model_y_suv"
        "silver BMW sedan" → "silver_bmw_sedan"
        "person in blue jacket" → "person_blue_jacket"

    Strips filler words like "unknown", "visible", "a", "the", etc.
    """
    text = raw_description.lower().strip()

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
        r"\bperson\b" if entity_type == "person" else r"(?!)",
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
        r"\bcar\b" if entity_type == "person" else r"(?!)",
        r"\binto\b",
        r"\baway\b",
        r"\btoward\b",
        r"\btowards\b",
        r"\band\b",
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

    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"[^a-z0-9 ]", "", text)
    text = re.sub(r"\s+", "_", text).strip("_")

    if entity_type == "person" and text and not text.startswith("person"):
        text = f"person_{text}"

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


class EntityMatcher:
    """3-tier entity matching: appearance+spatial, appearance-only, spatial-only."""

    SPATIAL_MATCH_THRESHOLD = 50
    SPATIAL_TIGHT_THRESHOLD = 30
    MAX_SPATIAL_HISTORY = 50
    MAX_VISIT_TIMESTAMPS = 200
    REGULAR_THRESHOLD = 5

    def match_entity(
        self,
        entities: dict[str, TrackedEntity],
        appearance_key: str,
        centroid_xy: tuple[float, float],
        camera_id: str,
    ) -> tuple[TrackedEntity | None, float]:
        """Find the best matching existing entity.

        Matching tiers:
          1. Exact appearance + spatial match → 0.95
          2. Appearance-only match → 0.70
          3. Spatial-only match with same type → 0.60
          4. No match → None, 0.0
        """
        candidates = [e for e in entities.values() if e.camera_id == camera_id]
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
        new_words = set(appearance_key.split("_"))
        for e in candidates:
            if e.entity_type == etype and etype != "unknown":
                if (
                    _distance(centroid_xy, e.spatial_cluster)
                    < self.SPATIAL_TIGHT_THRESHOLD
                ):
                    existing_words = set(e.appearance_key.split("_"))
                    overlap = new_words & existing_words
                    meaningful = overlap - {"person", "vehicle", "car", "unknown"}
                    if meaningful:
                        return e, 0.60

        return None, 0.0

    def match_or_create(
        self,
        entities: dict[str, TrackedEntity],
        appearance_key: str,
        centroid_xy: tuple[float, float],
        camera_id: str,
        entity_type: str = "",
    ) -> TrackedEntity:
        """Match to an existing entity or create a new one."""
        now = datetime.now(timezone.utc).isoformat()

        if not entity_type:
            entity_type = extract_type(appearance_key)

        matched, confidence = self.match_entity(
            entities, appearance_key, centroid_xy, camera_id
        )

        if matched:
            matched.last_seen = now
            matched.times_seen += 1
            matched.confidence = confidence
            matched.is_regular = matched.times_seen >= self.REGULAR_THRESHOLD

            n = min(matched.times_seen, 20)
            cx = (matched.spatial_cluster[0] * (n - 1) + centroid_xy[0]) / n
            cy = (matched.spatial_cluster[1] * (n - 1) + centroid_xy[1]) / n
            matched.spatial_cluster = (cx, cy)

            matched.spatial_history.append(centroid_xy)
            if len(matched.spatial_history) > self.MAX_SPATIAL_HISTORY:
                matched.spatial_history = matched.spatial_history[
                    -self.MAX_SPATIAL_HISTORY :
                ]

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
        entities[eid] = entity
        logger.info(
            "New entity %s: %s (%s) at (%.0f, %.0f)",
            eid,
            entity.display_name,
            entity_type,
            centroid_xy[0],
            centroid_xy[1],
        )
        return entity
