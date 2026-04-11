"""Semantic memory — baseline scene knowledge and known entities."""

from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime, timezone

from cortex.memory.helpers import _load_json
from cortex.memory.types import KnownEntity, SceneBaseline
from cortex.utils import person_key as _person_key, vehicle_key as _vehicle_key

logger = logging.getLogger("cortex.kg.memory")


def load_semantic(baselines: dict[str, SceneBaseline], semantic_path):
    data = _load_json(semantic_path, {})
    for cam_id, baseline_data in data.items():
        known_v = [KnownEntity(**e) for e in baseline_data.get("known_vehicles", [])]
        known_p = [KnownEntity(**e) for e in baseline_data.get("known_persons", [])]
        baselines[cam_id] = SceneBaseline(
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


def get_baseline(
    baselines: dict[str, SceneBaseline], camera_id: str, camera_name: str = ""
) -> SceneBaseline:
    if camera_id not in baselines:
        baselines[camera_id] = SceneBaseline(
            camera_id=camera_id, camera_name=camera_name
        )
    return baselines[camera_id]


def update_baseline(
    baselines: dict[str, SceneBaseline],
    hourly_activity: dict[str, dict[int, list[int]]],
    camera_id: str,
    camera_name: str,
    entities: dict,
):
    now = datetime.now(timezone.utc).isoformat()
    baseline = get_baseline(baselines, camera_id, camera_name)
    baseline.total_observations += 1
    baseline.last_updated = now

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
            baseline.known_vehicles.append(
                KnownEntity(
                    entity_type="vehicle",
                    key=key,
                    first_seen=now,
                    last_seen=now,
                    times_seen=1,
                )
            )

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
            baseline.known_persons.append(
                KnownEntity(
                    entity_type="person",
                    key=key,
                    first_seen=now,
                    last_seen=now,
                    times_seen=1,
                )
            )

    action = entities.get("action", "")
    if action and action not in baseline.typical_actions:
        baseline.typical_actions.append(action)
        if len(baseline.typical_actions) > 10:
            baseline.typical_actions = baseline.typical_actions[-10:]

    now_dt = datetime.now(timezone.utc)
    hour = now_dt.hour
    dow = now_dt.weekday()
    cam_hourly = hourly_activity.setdefault(camera_id, {})
    hour_key = str(hour)
    if hour_key not in cam_hourly:
        cam_hourly[hour_key] = []
    people_count = entities.get("people_count", len(entities.get("persons", [])))
    cam_hourly[hour_key].append(people_count)
    if len(cam_hourly[hour_key]) > 100:
        cam_hourly[hour_key] = cam_hourly[hour_key][-100:]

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

        if baseline.total_observations >= 5:
            types = [
                s.get("scene_type", "")
                for s in baseline.scene_history
                if s.get("scene_type")
            ]
            if types:
                baseline.learned_scene_type = Counter(types).most_common(1)[0][0]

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
        existing = next(
            (p for p in baseline.activity_patterns if p.get("activity") == activity),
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
        if len(baseline.activity_patterns) > 50:
            baseline.activity_patterns.sort(
                key=lambda p: p.get("times_observed", 0), reverse=True
            )
            baseline.activity_patterns = baseline.activity_patterns[:50]
