"""Procedural memory — learned rules and persistence."""

from __future__ import annotations

import json
from pathlib import Path


DEFAULT_RULES = [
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
]


def severity_rank(s: str) -> int:
    return {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}.get(s, 0)


def save_rules(rules: list[dict], procedural_path: Path):
    procedural_path.write_text(json.dumps(rules, indent=2, ensure_ascii=False))
