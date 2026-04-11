"""Episodic memory — timestamped event recording."""

from __future__ import annotations

from datetime import datetime, timezone


def record_episode(
    episodic: list[dict],
    camera_id: str,
    description: str,
    entities: dict,
    change_type: str,
    change_detail: str,
    severity: str = "info",
):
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
    episodic.append(episode)
    if len(episodic) > 500:
        del episodic[: len(episodic) - 500]
    return episode
