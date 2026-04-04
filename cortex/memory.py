"""Agent Memory System for Trio — episodic, semantic, and procedural memory.

Episodic:  "What happened?" — timestamped events (stored in SQLite events table)
Semantic:  "What's normal?" — baseline scene knowledge, known entities (SQLite)
Procedural: "How to react?" — learned rules (JSON, rarely changes)

In-memory state is used during pipeline execution. Persistence is handled by
cortex/db.py (SQLite) — no more JSON file writes except procedural rules.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger("trio.kg.memory")


@dataclass
class KnownEntity:
    """An entity that has been seen enough times to be 'known'."""

    entity_type: str  # vehicle, person
    key: str  # "gray tesla model y", "mail carrier in uniform"
    first_seen: str = ""
    last_seen: str = ""
    times_seen: int = 0
    is_regular: bool = False  # seen 3+ times = regular


@dataclass
class SceneContext:
    """A snapshot of scene-level understanding at a point in time."""

    timestamp: str = ""
    hour: int = 0
    dow: int = 0  # 0=Mon
    scene_type: str = ""  # "urban plaza", "parking lot"
    activity_level: str = ""  # "quiet", "moderate", "busy"
    mood: str = ""  # "calm", "active", "tense"
    people_count: int = 0
    vehicle_count: int = 0
    activities: list[str] = field(default_factory=list)  # ["walking", "sightseeing"]


@dataclass
class ActivityPattern:
    """A learned recurring activity at a specific time."""

    activity: str  # "vendor appears", "taxi queue forms"
    typical_hours: list[int] = field(default_factory=list)
    typical_days: list[int] = field(default_factory=list)  # 0=Mon
    times_observed: int = 0
    first_seen: str = ""
    last_seen: str = ""


@dataclass
class SceneBaseline:
    """What's 'normal' for a camera location."""

    camera_id: str
    camera_name: str
    known_vehicles: list[KnownEntity] = field(default_factory=list)
    known_persons: list[KnownEntity] = field(default_factory=list)
    quiet_hours: tuple[int, int] = (22, 6)  # 10pm - 6am
    avg_people_per_hour: float = 0.0
    typical_actions: list[str] = field(default_factory=list)  # ["parked", "walking"]
    total_observations: int = 0
    last_updated: str = ""

    # Feature 1: Scene context history — what the scene looks like over time
    scene_history: list[dict] = field(
        default_factory=list
    )  # last N SceneContext snapshots
    learned_scene_type: str = ""  # most common scene_type
    typical_activity_levels: dict[int, str] = field(
        default_factory=dict
    )  # hour → usual level

    # Feature 2: Activity patterns — what activities happen when
    activity_patterns: list[dict] = field(default_factory=dict)  # ActivityPattern dicts


class AgentMemory:
    """Persistent memory system for camera scene understanding."""

    def __init__(self, memory_dir: str | Path):
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)

        # Episodic: what happened (list of change events)
        self.episodic_path = self.memory_dir / "episodic.json"
        self.episodic: list[dict] = self._load_json(self.episodic_path, [])

        # Semantic: what's normal (per-camera baseline)
        self.semantic_path = self.memory_dir / "semantic.json"
        self._baselines: dict[str, SceneBaseline] = {}
        self._load_semantic()

        # Procedural: learned rules
        self.procedural_path = self.memory_dir / "procedural.json"
        self.rules: list[dict] = self._load_json(
            self.procedural_path,
            [
                # Default rules
                {
                    "condition": "person_detected AND quiet_hours",
                    "severity": "high",
                    "label": "After-hours person",
                },
                {
                    "condition": "unknown_vehicle AND quiet_hours",
                    "severity": "high",
                    "label": "Unknown vehicle at night",
                },
                {
                    "condition": "security_relevant",
                    "severity": "high",
                    "label": "Security event",
                },
                {
                    "condition": "unknown_vehicle AND active_hours",
                    "severity": "low",
                    "label": "Unknown vehicle (daytime)",
                },
                {
                    "condition": "regular_vehicle_absent",
                    "severity": "info",
                    "label": "Regular vehicle absent",
                },
            ],
        )

        # Hourly activity patterns (for learning what's normal per hour)
        self.hourly_path = self.memory_dir / "hourly_patterns.json"
        self.hourly_activity: dict[str, dict[int, list[int]]] = self._load_json(
            self.hourly_path, {}
        )

    def _load_json(self, path: Path, default):
        if path.exists():
            try:
                return json.loads(path.read_text())
            except Exception:
                pass
        return default

    def _load_semantic(self):
        data = self._load_json(self.semantic_path, {})
        for cam_id, baseline_data in data.items():
            known_v = [
                KnownEntity(**e) for e in baseline_data.get("known_vehicles", [])
            ]
            known_p = [KnownEntity(**e) for e in baseline_data.get("known_persons", [])]
            self._baselines[cam_id] = SceneBaseline(
                camera_id=cam_id,
                camera_name=baseline_data.get("camera_name", ""),
                known_vehicles=known_v,
                known_persons=known_p,
                quiet_hours=tuple(baseline_data.get("quiet_hours", [22, 6])),
                avg_people_per_hour=baseline_data.get("avg_people_per_hour", 0),
                typical_actions=baseline_data.get("typical_actions", []),
                total_observations=baseline_data.get("total_observations", 0),
                last_updated=baseline_data.get("last_updated", ""),
                scene_history=baseline_data.get("scene_history", []),
                learned_scene_type=baseline_data.get("learned_scene_type", ""),
                typical_activity_levels={
                    int(k): v
                    for k, v in baseline_data.get("typical_activity_levels", {}).items()
                },
                activity_patterns=baseline_data.get("activity_patterns", []),
            )

    def save(self):
        """Persist memory. Scene history, activity patterns, entities, and V-JEPA vectors
        are now written to SQLite in real-time by the pipeline (cortex/db.py).
        This method only saves procedural rules (static, rarely change)."""
        # Procedural rules only — everything else is in DB
        self.procedural_path.write_text(
            json.dumps(self.rules, indent=2, ensure_ascii=False)
        )

    # ── Semantic Memory: Learn what's normal ──

    def get_baseline(self, camera_id: str, camera_name: str = "") -> SceneBaseline:
        if camera_id not in self._baselines:
            self._baselines[camera_id] = SceneBaseline(
                camera_id=camera_id, camera_name=camera_name
            )
        return self._baselines[camera_id]

    def update_baseline(self, camera_id: str, camera_name: str, entities: dict):
        """Update semantic memory with a new observation."""
        now = datetime.now(timezone.utc).isoformat()
        baseline = self.get_baseline(camera_id, camera_name)
        baseline.total_observations += 1
        baseline.last_updated = now

        # Update known vehicles
        for v in entities.get("vehicles", []):
            key = _vehicle_key(v)
            if not key:
                continue
            existing = next(
                (kv for kv in baseline.known_vehicles if kv.key == key), None
            )
            if existing:
                existing.times_seen += 1
                existing.last_seen = now
                if existing.times_seen >= 3:
                    existing.is_regular = True
            else:
                baseline.known_vehicles.append(
                    KnownEntity(
                        entity_type="vehicle",
                        key=key,
                        first_seen=now,
                        last_seen=now,
                        times_seen=1,
                    )
                )

        # Update known persons (by role, since we can't do ReID)
        for p in entities.get("persons", []):
            key = _person_key(p)
            if not key:
                continue
            existing = next(
                (kp for kp in baseline.known_persons if kp.key == key), None
            )
            if existing:
                existing.times_seen += 1
                existing.last_seen = now
                if existing.times_seen >= 5:
                    existing.is_regular = True
            else:
                baseline.known_persons.append(
                    KnownEntity(
                        entity_type="person",
                        key=key,
                        first_seen=now,
                        last_seen=now,
                        times_seen=1,
                    )
                )

        # Track typical actions
        action = entities.get("action", "")
        if action and action not in baseline.typical_actions:
            baseline.typical_actions.append(action)
            if len(baseline.typical_actions) > 10:
                baseline.typical_actions = baseline.typical_actions[-10:]

        # Track hourly activity patterns
        now_dt = datetime.now(timezone.utc)
        hour = now_dt.hour
        dow = now_dt.weekday()
        cam_hourly = self.hourly_activity.setdefault(camera_id, {})
        hour_key = str(hour)
        if hour_key not in cam_hourly:
            cam_hourly[hour_key] = []
        people_count = entities.get("people_count", len(entities.get("persons", [])))
        cam_hourly[hour_key].append(people_count)
        if len(cam_hourly[hour_key]) > 100:
            cam_hourly[hour_key] = cam_hourly[hour_key][-100:]

        # ── Feature 1: Record scene context snapshot ──
        scene_type = entities.get("scene_type", "")
        activity_level = entities.get("activity_level", "")
        mood = entities.get("mood", "")
        if scene_type or activity_level:
            logger.info(
                "Scene context: type=%s level=%s mood=%s",
                scene_type,
                activity_level,
                mood,
            )

        if scene_type or activity_level:
            # Extract activities from VLM persons/vehicles
            activities = []
            for p in entities.get("persons", []):
                a = p.get("action", "")
                if a and a not in ("unknown", ""):
                    activities.append(a)
            for v in entities.get("vehicles", []):
                a = v.get("action", "")
                if a and a not in ("unknown", ""):
                    activities.append(f"vehicle:{a}")

            snapshot = {
                "timestamp": now,
                "hour": hour,
                "dow": dow,
                "scene_type": scene_type,
                "activity_level": activity_level,
                "mood": mood,
                "people_count": people_count,
                "vehicle_count": len(entities.get("vehicles", [])),
                "activities": activities[:5],
            }
            baseline.scene_history.append(snapshot)
            if len(baseline.scene_history) > 200:
                baseline.scene_history = baseline.scene_history[-200:]

            # Learn the dominant scene type
            from collections import Counter

            if baseline.total_observations >= 5:
                types = [
                    s.get("scene_type", "")
                    for s in baseline.scene_history
                    if s.get("scene_type")
                ]
                if types:
                    baseline.learned_scene_type = Counter(types).most_common(1)[0][0]

            # Learn typical activity level per hour
            if activity_level:
                levels_this_hour = [
                    s.get("activity_level", "")
                    for s in baseline.scene_history
                    if s.get("hour") == hour and s.get("activity_level")
                ]
                if len(levels_this_hour) >= 3:
                    baseline.typical_activity_levels[hour] = Counter(
                        levels_this_hour
                    ).most_common(1)[0][0]

        # ── Feature 2: Accumulate activity patterns ──
        all_activities = set()
        for p in entities.get("persons", []):
            a = p.get("action", "")
            if a and len(a) > 3 and a not in ("unknown",):
                all_activities.add(a)
        for v in entities.get("vehicles", []):
            a = v.get("action", "")
            if a and len(a) > 3 and a not in ("unknown",):
                all_activities.add(f"vehicle: {a}")

        if not isinstance(baseline.activity_patterns, list):
            baseline.activity_patterns = []

        for activity in all_activities:
            # Find or create pattern
            existing = next(
                (
                    p
                    for p in baseline.activity_patterns
                    if p.get("activity") == activity
                ),
                None,
            )
            if existing:
                existing["times_observed"] = existing.get("times_observed", 0) + 1
                existing["last_seen"] = now
                if hour not in existing.get("typical_hours", []):
                    existing.setdefault("typical_hours", []).append(hour)
                if dow not in existing.get("typical_days", []):
                    existing.setdefault("typical_days", []).append(dow)
            else:
                baseline.activity_patterns.append(
                    {
                        "activity": activity,
                        "typical_hours": [hour],
                        "typical_days": [dow],
                        "times_observed": 1,
                        "first_seen": now,
                        "last_seen": now,
                    }
                )
            # Cap patterns list
            if len(baseline.activity_patterns) > 50:
                baseline.activity_patterns.sort(
                    key=lambda p: p.get("times_observed", 0), reverse=True
                )
                baseline.activity_patterns = baseline.activity_patterns[:50]

    # ── Episodic Memory: What happened ──

    def record_episode(
        self,
        camera_id: str,
        description: str,
        entities: dict,
        change_type: str,
        change_detail: str,
        severity: str = "info",
    ):
        """Record a meaningful event (only called when something changed)."""
        episode = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "camera_id": camera_id,
            "description": description,
            "change_type": change_type,
            "change_detail": change_detail,
            "severity": severity,
            "people_count": entities.get("people_count", 0),
            "vehicle_count": len(entities.get("vehicles", [])),
            "security_relevant": entities.get("security_relevant", False),
        }
        self.episodic.append(episode)
        # C2 fix: cap in-memory episodic list
        if len(self.episodic) > 500:
            self.episodic = self.episodic[-500:]
        return episode

    # ── Anomaly Detection: Is this normal? ──

    def assess_anomaly(self, camera_id: str, entities: dict) -> dict:
        """Check if current observation deviates from semantic baseline."""
        baseline = self.get_baseline(camera_id)
        anomalies = []
        severity = "info"
        hour = datetime.now(timezone.utc).hour

        # Check for unknown vehicles
        current_vehicles = set(
            _vehicle_key(v) for v in entities.get("vehicles", []) if _vehicle_key(v)
        )
        known_vehicles = set(kv.key for kv in baseline.known_vehicles if kv.is_regular)
        unknown_vehicles = current_vehicles - known_vehicles

        if unknown_vehicles:
            anomalies.append(f"Unknown vehicle(s): {', '.join(unknown_vehicles)}")
            severity = "medium"

        # Check for missing regular vehicles (only alert once, not every cycle)
        if baseline.total_observations > 10:
            missing_regulars = known_vehicles - current_vehicles
            # Only alert if a vehicle was seen in previous 3 observations and is now gone
            recently_seen = set()
            for ep in self.episodic[-3:]:
                if "vehicle" in ep.get("change_detail", "").lower():
                    pass  # we don't track per-vehicle in episodes yet
            # Simple: only alert if we haven't already alerted about this in last 10 episodes
            already_alerted = any(
                "absent" in ep.get("change_detail", "") for ep in self.episodic[-10:]
            )
            if missing_regulars and not already_alerted:
                anomalies.append(
                    f"Regular vehicle(s) absent: {', '.join(missing_regulars)}"
                )

        # Check for people during quiet hours
        quiet_start, quiet_end = baseline.quiet_hours
        is_quiet = hour >= quiet_start or hour < quiet_end
        people_count = entities.get("people_count", len(entities.get("persons", [])))

        if is_quiet and people_count > 0:
            anomalies.append(f"Person detected during quiet hours ({hour:02d}:00)")
            severity = "high"

        # Check for security-relevant events
        if entities.get("security_relevant"):
            anomalies.append("Security-relevant activity detected")
            severity = "high"

        # Apply procedural rules
        for rule in self.rules:
            cond = rule.get("condition", "")
            matched = False
            if (
                "person_detected AND quiet_hours" in cond
                and is_quiet
                and people_count > 0
            ):
                matched = True
            elif (
                "unknown_vehicle AND quiet_hours" in cond
                and is_quiet
                and unknown_vehicles
            ):
                matched = True
            elif "security_relevant" in cond and entities.get("security_relevant"):
                matched = True
            elif (
                "unknown_vehicle AND active_hours" in cond
                and not is_quiet
                and unknown_vehicles
            ):
                matched = True
            elif "regular_vehicle_absent" in cond and baseline.total_observations > 10:
                missing = known_vehicles - current_vehicles
                matched = bool(missing)

            if matched:
                rule_severity = rule.get("severity", "info")
                if severity_rank(rule_severity) > severity_rank(severity):
                    severity = rule_severity
                if rule.get("label") and rule["label"] not in [a for a in anomalies]:
                    anomalies.append(f"[Rule: {rule['label']}]")

        # Check if current people count is unusual for this hour
        cam_hourly = self.hourly_activity.get(baseline.camera_id, {})
        hour_data = cam_hourly.get(str(hour), [])
        if len(hour_data) > 10:
            avg = sum(hour_data) / len(hour_data)
            if people_count > avg * 3 and people_count > 2:
                anomalies.append(
                    f"Unusual activity: {people_count} people (avg for this hour: {avg:.0f})"
                )
                severity = max(severity, "medium", key=severity_rank)

        return {
            "is_anomaly": len(anomalies) > 0,
            "anomalies": anomalies,
            "severity": severity,
            "is_quiet_hours": is_quiet,
            "unknown_vehicles": list(unknown_vehicles),
            "baseline_observations": baseline.total_observations,
        }


def severity_rank(s: str) -> int:
    return {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}.get(s, 0)


def _vehicle_key(v: dict) -> str:
    vtype = v.get("type", "").lower().strip()
    color = v.get("color", "").lower().strip()
    brand = v.get("brand", "").lower().strip()
    key = f"{color} {brand} {vtype}".strip()
    return key if len(key) > 2 else ""


def _person_key(p: dict) -> str:
    role = p.get("role", "unknown").lower()
    attire = p.get("attire", "unknown").lower()
    if role == "unknown" and attire == "unknown":
        return ""
    return f"{attire} {role}".strip()
