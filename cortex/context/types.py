from __future__ import annotations

from dataclasses import dataclass, field

# Per-scene-type directives — tells VLM what to focus on
SCENE_DIRECTIVES = {
    "residential": [
        "Report unknown persons or vehicles not previously seen",
        "Note package deliveries and their carriers",
        "Flag anyone lingering without clear purpose",
    ],
    "parking": [
        "Track vehicle arrivals and departures with make/model/color",
        "Note persons approaching vehicles (potential break-in vs owner)",
        "Flag vehicles in handicapped spots without placards",
    ],
    "retail": [
        "Count customer entries and exits with direction",
        "Note demographic mix (age, gender) for analytics",
        "Flag loitering, shoplifting behavior, or disturbances",
    ],
    "security": [
        "Monitor for unauthorized access and tailgating",
        "Track badge-less individuals near restricted areas",
        "Flag propped doors and unusual after-hours activity",
    ],
    "traffic": [
        "Count pedestrians and vehicles with direction of travel",
        "Note congestion, accidents, or unusual gathering",
        "Track public transit (buses, taxis) patterns",
    ],
    "default": [
        "Report what is NEW, DIFFERENT, or UNUSUAL",
        "Describe people (age, clothing, items carried) and vehicles (make, model, color)",
        "Note any security-relevant activity",
    ],
}

# Scene type → recommended context plugins (static mapping)
# Future: LLM auto-discovers which plugins it needs (MCP-style tool-use)
SCENE_PLUGINS: dict[str, list[str]] = {
    "residential": ["weather"],
    "parking": ["weather"],
    "retail": ["weather", "business_hours"],
    "security": ["weather", "access_control"],
    "traffic": ["weather", "traffic_incidents"],
    "airport": ["weather", "flight_schedule"],
    "warehouse": ["weather", "shipping_schedule"],
    "default": ["weather"],
}


@dataclass
class EnrichmentContext:
    """Legacy compatibility wrapper."""

    camera_id: str
    location: str = ""
    timezone_offset: int = 0
    local_time: str = ""
    weather: str = ""
    weather_detail: dict = field(default_factory=dict)
    scene_hints: list[str] = field(default_factory=list)
    last_updated: float = 0.0
