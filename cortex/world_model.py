"""Lightweight World Model — JEPA-inspired scene understanding.

Predicts "what should be happening now" from learned entity routines,
then compares to actual observations. Anomaly = prediction ≠ reality.

No new ML models. Uses existing entity_tracker + synthesis data.

Academic reference:
  - LeCun's JEPA: predict in representation space, anomaly = prediction error
  - Fei-Fei Li: spatial relationships matter as much as object identity
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

logger = logging.getLogger("cortex.world_model")


# ---------------------------------------------------------------------------
# Routine Extraction
# ---------------------------------------------------------------------------


@dataclass
class EntityRoutine:
    """Learned temporal pattern for a specific entity."""

    entity_id: str
    display_name: str
    entity_type: str  # vehicle, person
    camera_id: str

    # Temporal pattern
    days_active: list[int] = field(default_factory=list)  # 0=Mon..6=Sun
    typical_hours: list[int] = field(default_factory=list)  # [8, 9, 17, 18]
    avg_hour: float = 0.0
    std_hour: float = 24.0  # high = no pattern
    frequency: str = ""  # "daily", "weekdays", "occasional", "rare"
    confidence: float = 0.0

    # Spatial pattern
    typical_position: tuple[float, float] = (0, 0)

    def is_expected_at(self, hour: int, dow: int) -> float:
        """Return 0-1 probability this entity is expected at this time."""
        if self.confidence < 0.3:
            return 0.0

        # Day match
        day_match = 1.0 if dow in self.days_active else 0.2

        # Hour match (Gaussian around avg_hour)
        if self.std_hour > 12:
            hour_match = 0.3  # no pattern
        else:
            diff = min(abs(hour - self.avg_hour), 24 - abs(hour - self.avg_hour))
            hour_match = math.exp(-0.5 * (diff / max(self.std_hour, 1)) ** 2)

        return day_match * hour_match


def extract_routines(entities: list, camera_id: str) -> list[EntityRoutine]:
    """Extract temporal routines from tracked entities' visit timestamps.

    Input: list of TrackedEntity (from entity_tracker)
    Output: list of EntityRoutine with learned patterns
    """
    routines = []
    for entity in entities:
        if entity.camera_id != camera_id:
            continue
        if entity.times_seen < 3:
            continue

        timestamps = entity.visit_timestamps
        if len(timestamps) < 3:
            continue

        # Parse timestamps
        hours = []
        dows = []
        days_seen = set()
        for ts in timestamps:
            try:
                dt = datetime.fromisoformat(ts)
                hours.append(dt.hour + dt.minute / 60)
                dows.append(dt.weekday())
                days_seen.add(dt.strftime("%Y-%m-%d"))
            except Exception:
                continue

        if len(hours) < 3:
            continue

        # Compute temporal statistics
        avg_hour = sum(hours) / len(hours)
        std_hour = (sum((h - avg_hour) ** 2 for h in hours) / len(hours)) ** 0.5

        # Day pattern
        dow_counts = Counter(dows)
        active_days = [
            d for d, c in dow_counts.items() if c >= max(1, len(days_seen) * 0.3)
        ]

        # Frequency classification
        total_days = len(days_seen)
        if total_days >= 5 and std_hour < 3:
            frequency = "daily" if len(active_days) >= 5 else "weekdays"
        elif total_days >= 3:
            frequency = "regular"
        else:
            frequency = "occasional"

        # Confidence based on consistency
        time_consistency = max(0, 1 - std_hour / 12)  # 0 if std=12h, 1 if std=0
        data_volume = min(1, total_days / 7)  # full confidence after 7 days
        confidence = time_consistency * 0.6 + data_volume * 0.4

        typical_hours = sorted(set(int(h) for h in hours))

        routine = EntityRoutine(
            entity_id=entity.entity_id,
            display_name=entity.display_name,
            entity_type=entity.entity_type,
            camera_id=camera_id,
            days_active=active_days,
            typical_hours=typical_hours[:5],
            avg_hour=round(avg_hour, 1),
            std_hour=round(std_hour, 1),
            frequency=frequency,
            confidence=round(confidence, 2),
            typical_position=entity.spatial_cluster,
        )
        routines.append(routine)

    return sorted(routines, key=lambda r: r.confidence, reverse=True)


# ---------------------------------------------------------------------------
# Scene State Prediction + Comparison
# ---------------------------------------------------------------------------


@dataclass
class ExpectedEntity:
    """An entity expected to be present at a given time."""

    entity_id: str
    display_name: str
    probability: float  # 0-1
    typical_position: tuple[float, float]
    routine: EntityRoutine


@dataclass
class SceneAnomaly:
    """A difference between expected and actual scene state."""

    anomaly_type: str  # "wrong_entity_type", "missing", "unexpected", "wrong_time"
    entity_name: str
    severity: str  # "info", "medium", "high", "critical"
    confidence: float
    explanation: str


@dataclass
class SceneState:
    """Predicted vs actual scene state."""

    camera_id: str
    timestamp: str
    expected_entities: list[ExpectedEntity]
    actual_entities: list[dict]  # from entity_tracker
    anomalies: list[SceneAnomaly]
    summary: str


# Keywords that indicate non-pedestrian behavior in VLM descriptions
_VEHICLE_BEHAVIOR_KEYWORDS = [
    "bicycle",
    "bike",
    "cycling",
    "cyclist",
    "skateboard",
    "skating",
    "skateboarder",
    "scooter",
    "cart",
    "wheelchair",
    "riding",
    "driving",
]


def extract_behaviors(description: str) -> list[str]:
    """Extract behavior keywords from VLM description text.

    Returns list of detected behaviors like 'cycling', 'skateboarding'.
    This catches cases where YOLO classifies a cyclist as 'person'
    but VLM describes them as 'person riding a bicycle'.
    """
    desc_lower = description.lower()
    behaviors = []
    for kw in _VEHICLE_BEHAVIOR_KEYWORDS:
        if kw in desc_lower:
            behaviors.append(kw)
    return behaviors


@dataclass
class SceneProfile:
    """Learned profile of what entity types and behaviors belong in this scene.

    Built incrementally from observations. If a scene has only ever seen
    "person" entities walking, a "vehicle" or "cyclist" appearing is a
    behavioral anomaly regardless of count changes.
    """

    camera_id: str
    entity_type_counts: dict[str, int] = field(
        default_factory=dict
    )  # type → total observations
    behavior_counts: dict[str, int] = field(default_factory=dict)  # behavior → count
    total_observations: int = 0

    def update(self, entity_types: list[str], behaviors: list[str] | None = None):
        """Record observed entity types and behaviors from one frame/event."""
        self.total_observations += 1
        for t in entity_types:
            self.entity_type_counts[t] = self.entity_type_counts.get(t, 0) + 1
        for b in behaviors or []:
            self.behavior_counts[b] = self.behavior_counts.get(b, 0) + 1

    def expected_types(self, min_frequency: float = 0.05) -> set[str]:
        """Return entity types that appear in at least min_frequency of observations."""
        if self.total_observations < 5:
            return set()  # not enough data to judge
        return {
            t
            for t, c in self.entity_type_counts.items()
            if c / self.total_observations >= min_frequency
        }

    def is_anomalous_type(self, entity_type: str) -> bool:
        """Return True if this entity type has never or rarely been seen here."""
        if self.total_observations < 20:
            return False  # need sufficient observations to judge
        count = self.entity_type_counts.get(entity_type, 0)
        return count / self.total_observations < 0.03  # <3% = anomalous

    def is_anomalous_behavior(self, behavior: str) -> bool:
        """Return True if this behavior has never or rarely been seen here."""
        if self.total_observations < 10:
            return False  # need more data for behavior patterns
        count = self.behavior_counts.get(behavior, 0)
        return count / self.total_observations < 0.03  # <3% = anomalous

    def to_dict(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "entity_type_counts": self.entity_type_counts,
            "behavior_counts": self.behavior_counts,
            "total_observations": self.total_observations,
        }

    @classmethod
    def from_dict(cls, d: dict) -> SceneProfile:
        return cls(
            camera_id=d["camera_id"],
            entity_type_counts=d.get("entity_type_counts", {}),
            behavior_counts=d.get("behavior_counts", {}),
            total_observations=d.get("total_observations", 0),
        )


class WorldModel:
    """Predicts expected scene state and detects deviations.

    Usage:
        model = WorldModel()
        routines = extract_routines(tracked_entities, camera_id)
        state = model.predict_and_compare(
            camera_id, routines, actual_detections, timestamp)
        for anomaly in state.anomalies:
            print(f"[{anomaly.severity}] {anomaly.explanation}")
    """

    def __init__(self):
        self._scene_profiles: dict[str, SceneProfile] = {}
        self._vjepa_history: dict[str, list] = {}  # cam_id → [(ts, vec), ...]

    def load_vjepa_history(self, path: str):
        """Load V-JEPA vector history for semantic retrieval."""
        import json
        from pathlib import Path

        p = Path(path)
        if p.exists():
            try:
                data = json.loads(p.read_text())
                for cam_id, entries in data.items():
                    self._vjepa_history[cam_id] = [(e["ts"], e["vec"]) for e in entries]
                logger.info(
                    "Loaded V-JEPA history: %s",
                    {k: len(v) for k, v in self._vjepa_history.items()},
                )
            except Exception:
                pass

    def update_vjepa_history(self, camera_id: str, timestamp: str, vector: list):
        """Add a V-JEPA vector to history."""
        if camera_id not in self._vjepa_history:
            self._vjepa_history[camera_id] = []
        self._vjepa_history[camera_id].append((timestamp, vector))
        if len(self._vjepa_history[camera_id]) > 500:
            self._vjepa_history[camera_id] = self._vjepa_history[camera_id][-500:]

    def find_similar_moments(
        self,
        camera_id: str,
        current_vector: list,
        top_k: int = 3,
        exclude_recent: int = 10,
    ) -> list[dict]:
        """Find past moments with similar scene vectors (semantic retrieval).

        Returns the top_k most similar historical moments, excluding the most
        recent `exclude_recent` entries (to avoid matching the current session).
        """
        import numpy as np

        history = self._vjepa_history.get(camera_id, [])
        if len(history) < exclude_recent + 5:
            return []

        curr = np.array(current_vector)
        curr_norm = np.linalg.norm(curr)
        if curr_norm < 1e-8:
            return []

        # Search in history, excluding recent entries
        candidates = history[:-exclude_recent] if exclude_recent > 0 else history
        results = []
        for ts, vec in candidates:
            v = np.array(vec)
            cos_sim = np.dot(curr, v) / (curr_norm * np.linalg.norm(v) + 1e-8)
            results.append({"timestamp": ts, "similarity": round(float(cos_sim), 4)})

        # Sort by similarity (highest first)
        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]

    def find_most_different_moment(
        self, camera_id: str, current_vector: list, exclude_recent: int = 10
    ) -> dict | None:
        """Find the historical moment LEAST similar to current (most anomalous contrast)."""
        import numpy as np

        history = self._vjepa_history.get(camera_id, [])
        if len(history) < exclude_recent + 5:
            return None

        curr = np.array(current_vector)
        candidates = history[:-exclude_recent] if exclude_recent > 0 else history

        min_sim = 1.0
        min_entry = None
        for ts, vec in candidates:
            v = np.array(vec)
            cos_sim = np.dot(curr, v) / (
                np.linalg.norm(curr) * np.linalg.norm(v) + 1e-8
            )
            if cos_sim < min_sim:
                min_sim = cos_sim
                min_entry = {"timestamp": ts, "similarity": round(float(cos_sim), 4)}

        return min_entry

    def get_scene_profile(self, camera_id: str) -> SceneProfile:
        """Get or create a scene profile for a camera."""
        if camera_id not in self._scene_profiles:
            self._scene_profiles[camera_id] = SceneProfile(camera_id=camera_id)
        return self._scene_profiles[camera_id]

    def update_scene_profile(
        self,
        camera_id: str,
        entity_types: list[str],
        behaviors: list[str] | None = None,
    ):
        """Update the scene profile with observed entity types and behaviors."""
        self.get_scene_profile(camera_id).update(entity_types, behaviors)

    def load_profiles(self, path: str):
        """Load scene profiles from JSON file."""
        import json
        from pathlib import Path

        p = Path(path)
        if p.exists():
            try:
                data = json.loads(p.read_text())
                for cam_id, d in data.items():
                    self._scene_profiles[cam_id] = SceneProfile.from_dict(d)
                logger.info("Loaded %d scene profiles", len(self._scene_profiles))
            except Exception:
                pass

    def save_profiles(self, path: str):
        """Save scene profiles to JSON file."""
        import json
        from pathlib import Path

        data = {cid: p.to_dict() for cid, p in self._scene_profiles.items()}
        Path(path).write_text(json.dumps(data, indent=2))

    def predict_expected(
        self,
        camera_id: str,
        routines: list[EntityRoutine],
        timestamp: datetime | None = None,
    ) -> list[ExpectedEntity]:
        """Predict which entities should be present right now."""
        ts = timestamp or datetime.now(timezone.utc)
        hour = ts.hour
        dow = ts.weekday()

        expected = []
        for r in routines:
            if r.camera_id != camera_id:
                continue
            prob = r.is_expected_at(hour, dow)
            if prob > 0.3:  # threshold for "expected"
                expected.append(
                    ExpectedEntity(
                        entity_id=r.entity_id,
                        display_name=r.display_name,
                        probability=round(prob, 2),
                        typical_position=r.typical_position,
                        routine=r,
                    )
                )
        return sorted(expected, key=lambda e: e.probability, reverse=True)

    def compare(
        self,
        expected: list[ExpectedEntity],
        actual_entities: list[dict],
        timestamp: datetime | None = None,
        camera_id: str = "",
        description: str = "",
    ) -> list[SceneAnomaly]:
        """Compare expected vs actual scene state. Return anomalies."""
        ts = timestamp or datetime.now(timezone.utc)
        hour = ts.hour
        anomalies = []

        expected_ids = {e.entity_id for e in expected}
        actual_ids = {a.get("entity_id") for a in actual_entities if a.get("entity_id")}

        # 0. Entity type anomaly — wrong type of entity for this scene
        if camera_id:
            profile = self.get_scene_profile(camera_id)

            # 0b. Behavior anomaly — VLM description contains unusual activities
            if description:
                behaviors = extract_behaviors(description)
                for behavior in behaviors:
                    if profile.is_anomalous_behavior(behavior):
                        is_quiet = hour >= 22 or hour < 6
                        sev = "high" if is_quiet else "medium"
                        anomalies.append(
                            SceneAnomaly(
                                anomaly_type="anomalous_behavior",
                                entity_name=behavior,
                                severity=sev,
                                confidence=0.75,
                                explanation=(
                                    f"Unusual behavior detected: '{behavior}' in a scene where "
                                    f"this activity has been seen in <3% of observations. "
                                    f"{'Night time — elevated concern.' if is_quiet else ''}"
                                ),
                            )
                        )
            for a in actual_entities:
                etype = a.get("entity_type", "")
                name = a.get("display_name", a.get("appearance_key", "Unknown"))
                if etype and profile.is_anomalous_type(etype):
                    expected_types = profile.expected_types()
                    is_quiet = hour >= 22 or hour < 6
                    sev = "critical" if is_quiet else "high"
                    anomalies.append(
                        SceneAnomaly(
                            anomaly_type="wrong_entity_type",
                            entity_name=name,
                            severity=sev,
                            confidence=0.85,
                            explanation=(
                                f"{etype.title()} detected in a scene that typically has only "
                                f"{', '.join(sorted(expected_types)) or 'unknown types'}. "
                                f"This entity type has been seen in <2% of observations. "
                                f"{'Night time — elevated concern.' if is_quiet else ''}"
                            ),
                        )
                    )

        # 1. Expected but missing (regular entity didn't show up)
        for e in expected:
            if e.probability > 0.7 and e.entity_id not in actual_ids:
                sev = "medium" if e.probability > 0.8 else "info"
                anomalies.append(
                    SceneAnomaly(
                        anomaly_type="missing",
                        entity_name=e.display_name,
                        severity=sev,
                        confidence=e.probability,
                        explanation=(
                            f"{e.display_name} is usually here at this time "
                            f"({e.routine.frequency}, avg {e.routine.avg_hour:.0f}:00) "
                            f"but is absent."
                        ),
                    )
                )

        # 2. Present but unexpected (entity here at unusual time)
        for a in actual_entities:
            eid = a.get("entity_id")
            name = a.get("display_name", a.get("appearance_key", "Unknown"))
            is_regular = a.get("is_regular", False)

            if eid and eid not in expected_ids:
                if not is_regular:
                    # Unknown entity = higher severity
                    is_quiet = hour >= 22 or hour < 6
                    sev = "high" if is_quiet else "medium"
                    anomalies.append(
                        SceneAnomaly(
                            anomaly_type="unexpected",
                            entity_name=name,
                            severity=sev,
                            confidence=0.7,
                            explanation=(
                                f"{name} detected but has no routine pattern here. "
                                f"{'Night time detection — elevated concern.' if is_quiet else ''}"
                                f"Seen {a.get('times_seen', 0)} times total."
                            ),
                        )
                    )
                else:
                    # Known regular but at unusual time
                    anomalies.append(
                        SceneAnomaly(
                            anomaly_type="wrong_time",
                            entity_name=name,
                            severity="info",
                            confidence=0.5,
                            explanation=(
                                f"{name} (regular) is here at an unusual time. "
                                f"Typically seen at different hours."
                            ),
                        )
                    )

        return anomalies

    def predict_and_compare(
        self,
        camera_id: str,
        routines: list[EntityRoutine],
        actual_entities: list[dict],
        timestamp: datetime | None = None,
        description: str = "",
    ) -> SceneState:
        """Full world model inference: predict → compare → explain."""
        ts = timestamp or datetime.now(timezone.utc)

        expected = self.predict_expected(camera_id, routines, ts)
        anomalies = self.compare(
            expected, actual_entities, ts, camera_id=camera_id, description=description
        )

        # Update scene profile AFTER comparison (so anomaly check uses prior state)
        entity_types = [
            a.get("entity_type", "") for a in actual_entities if a.get("entity_type")
        ]
        behaviors = extract_behaviors(description) if description else []
        if entity_types or behaviors:
            self.update_scene_profile(camera_id, entity_types, behaviors)

        # Generate summary
        if not anomalies:
            summary = f"Scene is normal. {len(expected)} expected entities, all accounted for."
        else:
            high = [a for a in anomalies if a.severity in ("high", "critical")]
            med = [a for a in anomalies if a.severity == "medium"]
            if high:
                summary = (
                    f"⚠️ {len(high)} high-severity anomalies detected. "
                    + high[0].explanation
                )
            elif med:
                summary = (
                    f"Notable: {len(med)} deviations from expected scene. "
                    + med[0].explanation
                )
            else:
                summary = f"Minor deviations: {len(anomalies)} informational notes."

        return SceneState(
            camera_id=camera_id,
            timestamp=ts.isoformat(),
            expected_entities=expected,
            actual_entities=actual_entities,
            anomalies=anomalies,
            summary=summary,
        )
