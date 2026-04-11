"""Anomaly detection — deviation from semantic baseline."""

from __future__ import annotations

from datetime import datetime, timezone

from cortex.memory.procedural import severity_rank
from cortex.memory.semantic import get_baseline
from cortex.utils import vehicle_key as _vehicle_key


def assess_anomaly(
    baselines,
    episodic: list[dict],
    rules: list[dict],
    hourly_activity: dict,
    camera_id: str,
    entities: dict,
) -> dict:
    baseline = get_baseline(baselines, camera_id)
    anomalies = []
    severity = "info"
    hour = datetime.now(timezone.utc).hour

    current_vehicles = set(
        _vehicle_key(v) for v in entities.get("vehicles", []) if _vehicle_key(v)
    )
    known_vehicles = set(kv.key for kv in baseline.known_vehicles if kv.is_regular)
    unknown_vehicles = current_vehicles - known_vehicles

    if unknown_vehicles:
        anomalies.append(f"Unknown vehicle(s): {', '.join(unknown_vehicles)}")
        severity = "medium"

    if baseline.total_observations > 10:
        missing_regulars = known_vehicles - current_vehicles
        already_alerted = any(
            "absent" in ep.get("change_detail", "") for ep in episodic[-10:]
        )
        if missing_regulars and not already_alerted:
            anomalies.append(
                f"Regular vehicle(s) absent: {', '.join(missing_regulars)}"
            )

    quiet_start, quiet_end = baseline.quiet_hours
    is_quiet = hour >= quiet_start or hour < quiet_end
    people_count = entities.get("people_count", len(entities.get("persons", [])))

    if is_quiet and people_count > 0:
        anomalies.append(f"Person detected during quiet hours ({hour:02d}:00)")
        severity = "high"

    if entities.get("security_relevant"):
        anomalies.append("Security-relevant activity detected")
        severity = "high"

    for rule in rules:
        cond = rule.get("condition", "")
        matched = False
        if "person_detected AND quiet_hours" in cond and is_quiet and people_count > 0:
            matched = True
        elif (
            "unknown_vehicle AND quiet_hours" in cond and is_quiet and unknown_vehicles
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

    cam_hourly = hourly_activity.get(baseline.camera_id, {})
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
