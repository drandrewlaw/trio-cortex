"""Agent Memory System for Trio — episodic, semantic, and procedural memory.

Episodic:  "What happened?" — timestamped events with entities
Semantic:  "What's normal?" — baseline scene knowledge, known entities
Procedural: "How to react?" — learned rules from past events

All persisted to JSON files. No external DB needed.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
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
        self.rules: list[dict] = self._load_json(self.procedural_path, [
            # Default rules
            {"condition": "person_detected AND quiet_hours", "severity": "high", "label": "After-hours person"},
            {"condition": "unknown_vehicle AND quiet_hours", "severity": "high", "label": "Unknown vehicle at night"},
            {"condition": "security_relevant", "severity": "high", "label": "Security event"},
            {"condition": "unknown_vehicle AND active_hours", "severity": "low", "label": "Unknown vehicle (daytime)"},
            {"condition": "regular_vehicle_absent", "severity": "info", "label": "Regular vehicle absent"},
        ])

        # Hourly activity patterns (for learning what's normal per hour)
        self.hourly_path = self.memory_dir / "hourly_patterns.json"
        self.hourly_activity: dict[str, dict[int, list[int]]] = self._load_json(self.hourly_path, {})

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
            known_v = [KnownEntity(**e) for e in baseline_data.get("known_vehicles", [])]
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
            )

    def save(self):
        """Persist all memory to disk."""
        # Episodic
        self.episodic_path.write_text(json.dumps(self.episodic[-500:], indent=2, ensure_ascii=False))

        # Semantic
        sem = {}
        for cam_id, b in self._baselines.items():
            sem[cam_id] = {
                "camera_name": b.camera_name,
                "known_vehicles": [asdict(e) for e in b.known_vehicles],
                "known_persons": [asdict(e) for e in b.known_persons],
                "quiet_hours": list(b.quiet_hours),
                "avg_people_per_hour": b.avg_people_per_hour,
                "typical_actions": b.typical_actions,
                "total_observations": b.total_observations,
                "last_updated": b.last_updated,
            }
        self.semantic_path.write_text(json.dumps(sem, indent=2, ensure_ascii=False))

        # Procedural
        self.procedural_path.write_text(json.dumps(self.rules, indent=2, ensure_ascii=False))

        # Hourly patterns
        self.hourly_path.write_text(json.dumps(self.hourly_activity, indent=2))

    # ── Semantic Memory: Learn what's normal ──

    def get_baseline(self, camera_id: str, camera_name: str = "") -> SceneBaseline:
        if camera_id not in self._baselines:
            self._baselines[camera_id] = SceneBaseline(camera_id=camera_id, camera_name=camera_name)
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
            existing = next((kv for kv in baseline.known_vehicles if kv.key == key), None)
            if existing:
                existing.times_seen += 1
                existing.last_seen = now
                if existing.times_seen >= 3:
                    existing.is_regular = True
            else:
                baseline.known_vehicles.append(KnownEntity(
                    entity_type="vehicle", key=key,
                    first_seen=now, last_seen=now, times_seen=1,
                ))

        # Update known persons (by role, since we can't do ReID)
        for p in entities.get("persons", []):
            key = _person_key(p)
            if not key:
                continue
            existing = next((kp for kp in baseline.known_persons if kp.key == key), None)
            if existing:
                existing.times_seen += 1
                existing.last_seen = now
                if existing.times_seen >= 5:
                    existing.is_regular = True
            else:
                baseline.known_persons.append(KnownEntity(
                    entity_type="person", key=key,
                    first_seen=now, last_seen=now, times_seen=1,
                ))

        # Track typical actions
        action = entities.get("action", "")
        if action and action not in baseline.typical_actions:
            baseline.typical_actions.append(action)
            if len(baseline.typical_actions) > 10:
                baseline.typical_actions = baseline.typical_actions[-10:]

        # Track hourly activity patterns
        hour = datetime.now(timezone.utc).hour
        cam_hourly = self.hourly_activity.setdefault(camera_id, {})
        hour_key = str(hour)
        if hour_key not in cam_hourly:
            cam_hourly[hour_key] = []
        people_count = entities.get("people_count", len(entities.get("persons", [])))
        cam_hourly[hour_key].append(people_count)
        # Keep last 100 observations per hour
        if len(cam_hourly[hour_key]) > 100:
            cam_hourly[hour_key] = cam_hourly[hour_key][-100:]

    # ── Episodic Memory: What happened ──

    def record_episode(self, camera_id: str, description: str, entities: dict,
                       change_type: str, change_detail: str, severity: str = "info"):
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
        current_vehicles = set(_vehicle_key(v) for v in entities.get("vehicles", []) if _vehicle_key(v))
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
            already_alerted = any("absent" in ep.get("change_detail", "") for ep in self.episodic[-10:])
            if missing_regulars and not already_alerted:
                anomalies.append(f"Regular vehicle(s) absent: {', '.join(missing_regulars)}")

        # Check for people during quiet hours
        quiet_start, quiet_end = baseline.quiet_hours
        is_quiet = (hour >= quiet_start or hour < quiet_end)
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
            if "person_detected AND quiet_hours" in cond and is_quiet and people_count > 0:
                matched = True
            elif "unknown_vehicle AND quiet_hours" in cond and is_quiet and unknown_vehicles:
                matched = True
            elif "security_relevant" in cond and entities.get("security_relevant"):
                matched = True
            elif "unknown_vehicle AND active_hours" in cond and not is_quiet and unknown_vehicles:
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
                anomalies.append(f"Unusual activity: {people_count} people (avg for this hour: {avg:.0f})")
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
