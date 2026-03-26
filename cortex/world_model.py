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
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone

logger = logging.getLogger("trio.world_model")


# ---------------------------------------------------------------------------
# Routine Extraction
# ---------------------------------------------------------------------------

@dataclass
class EntityRoutine:
    """Learned temporal pattern for a specific entity."""
    entity_id: str
    display_name: str
    entity_type: str       # vehicle, person
    camera_id: str

    # Temporal pattern
    days_active: list[int] = field(default_factory=list)  # 0=Mon..6=Sun
    typical_hours: list[int] = field(default_factory=list)  # [8, 9, 17, 18]
    avg_hour: float = 0.0
    std_hour: float = 24.0  # high = no pattern
    frequency: str = ""     # "daily", "weekdays", "occasional", "rare"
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
        active_days = [d for d, c in dow_counts.items() if c >= max(1, len(days_seen) * 0.3)]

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
    probability: float   # 0-1
    typical_position: tuple[float, float]
    routine: EntityRoutine


@dataclass
class SceneAnomaly:
    """A difference between expected and actual scene state."""
    anomaly_type: str    # "missing", "unexpected", "wrong_time", "wrong_position"
    entity_name: str
    severity: str        # "info", "medium", "high", "critical"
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

    def predict_expected(self, camera_id: str, routines: list[EntityRoutine],
                         timestamp: datetime | None = None) -> list[ExpectedEntity]:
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
                expected.append(ExpectedEntity(
                    entity_id=r.entity_id,
                    display_name=r.display_name,
                    probability=round(prob, 2),
                    typical_position=r.typical_position,
                    routine=r,
                ))
        return sorted(expected, key=lambda e: e.probability, reverse=True)

    def compare(self, expected: list[ExpectedEntity],
                actual_entities: list[dict],
                timestamp: datetime | None = None) -> list[SceneAnomaly]:
        """Compare expected vs actual scene state. Return anomalies."""
        ts = timestamp or datetime.now(timezone.utc)
        hour = ts.hour
        anomalies = []

        expected_ids = {e.entity_id for e in expected}
        actual_ids = {a.get("entity_id") for a in actual_entities if a.get("entity_id")}

        # 1. Expected but missing (regular entity didn't show up)
        for e in expected:
            if e.probability > 0.7 and e.entity_id not in actual_ids:
                sev = "medium" if e.probability > 0.8 else "info"
                anomalies.append(SceneAnomaly(
                    anomaly_type="missing",
                    entity_name=e.display_name,
                    severity=sev,
                    confidence=e.probability,
                    explanation=(
                        f"{e.display_name} is usually here at this time "
                        f"({e.routine.frequency}, avg {e.routine.avg_hour:.0f}:00) "
                        f"but is absent."
                    ),
                ))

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
                    anomalies.append(SceneAnomaly(
                        anomaly_type="unexpected",
                        entity_name=name,
                        severity=sev,
                        confidence=0.7,
                        explanation=(
                            f"{name} detected but has no routine pattern here. "
                            f"{'Night time detection — elevated concern.' if is_quiet else ''}"
                            f"Seen {a.get('times_seen', 0)} times total."
                        ),
                    ))
                else:
                    # Known regular but at unusual time
                    anomalies.append(SceneAnomaly(
                        anomaly_type="wrong_time",
                        entity_name=name,
                        severity="info",
                        confidence=0.5,
                        explanation=(
                            f"{name} (regular) is here at an unusual time. "
                            f"Typically seen at different hours."
                        ),
                    ))

        return anomalies

    def predict_and_compare(self, camera_id: str,
                             routines: list[EntityRoutine],
                             actual_entities: list[dict],
                             timestamp: datetime | None = None) -> SceneState:
        """Full world model inference: predict → compare → explain."""
        ts = timestamp or datetime.now(timezone.utc)

        expected = self.predict_expected(camera_id, routines, ts)
        anomalies = self.compare(expected, actual_entities, ts)

        # Generate summary
        if not anomalies:
            summary = f"Scene is normal. {len(expected)} expected entities, all accounted for."
        else:
            high = [a for a in anomalies if a.severity in ("high", "critical")]
            med = [a for a in anomalies if a.severity == "medium"]
            if high:
                summary = f"⚠️ {len(high)} high-severity anomalies detected. " + high[0].explanation
            elif med:
                summary = f"Notable: {len(med)} deviations from expected scene. " + med[0].explanation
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
