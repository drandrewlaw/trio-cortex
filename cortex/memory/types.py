"""Data types for Agent Memory System."""

from __future__ import annotations

from dataclasses import dataclass, field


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
class SceneMemoryProfile:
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
    )  # last N SceneMemoryProfile snapshots
    learned_scene_type: str = ""  # most common scene_type
    typical_activity_levels: dict[int, str] = field(
        default_factory=dict
    )  # hour → usual level

    # Feature 2: Activity patterns — what activities happen when
    activity_patterns: list[dict] = field(default_factory=dict)  # ActivityPattern dicts
