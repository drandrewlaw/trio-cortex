"""Scene change detection + entity deduplication.

Only produces events when something CHANGES:
- New person appears → event
- Person leaves → event
- New vehicle arrives → event
- Vehicle leaves → event
- Static scene (same cars parked) → no event

Uses two layers:
1. Frame-level: pixel diff to skip identical frames (fast, ~1ms)
2. Entity-level: compare current entities vs previous to detect changes
"""

from __future__ import annotations

import logging
import numpy as np
from dataclasses import dataclass, field

logger = logging.getLogger("trio.kg.tracker")


@dataclass
class SceneState:
    """Current known state of the scene."""

    persons: list[dict] = field(default_factory=list)
    vehicles: list[dict] = field(default_factory=list)
    people_count: int = 0
    description: str = ""


@dataclass
class SceneChange:
    """What changed between two frames."""

    changed: bool = False
    description: str = ""  # human-readable change description
    new_persons: list[dict] = field(default_factory=list)
    left_persons: list[dict] = field(default_factory=list)
    new_vehicles: list[dict] = field(default_factory=list)
    left_vehicles: list[dict] = field(default_factory=list)
    people_delta: int = 0  # +N or -N
    event_type: str = "none"  # none, person_appeared, person_left, vehicle_arrived, vehicle_left, activity


class SceneTracker:
    """Track scene state and detect changes."""

    def __init__(self, motion_threshold: float = 0.005):
        self.motion_threshold = motion_threshold
        self._prev_frame: np.ndarray | None = None
        self._prev_state: SceneState = SceneState()
        self._no_change_count: int = 0

    def has_motion(self, frame: np.ndarray) -> bool:
        """Fast pixel-diff motion detection. ~1ms."""
        if self._prev_frame is None:
            self._prev_frame = frame
            return True  # first frame always has "motion"

        # Downsample for speed
        h, w = frame.shape[1], frame.shape[2]
        small_curr = frame[:, ::4, ::4]  # 4x downsample
        small_prev = self._prev_frame[:, ::4, ::4]

        # Mean absolute difference
        diff = np.abs(
            small_curr.astype(np.float32) - small_prev.astype(np.float32)
        ).mean()
        self._prev_frame = frame

        has = diff > self.motion_threshold
        if not has:
            self._no_change_count += 1
        else:
            self._no_change_count = 0

        return has

    def detect_changes(
        self, current_entities: dict, current_description: str
    ) -> SceneChange:
        """Compare current entities with previous state. Return what changed."""
        curr_persons = current_entities.get("persons", [])
        curr_vehicles = current_entities.get("vehicles", [])
        curr_people_count = current_entities.get("people_count", len(curr_persons))

        prev = self._prev_state
        change = SceneChange()

        # ── People changes ──
        people_delta = curr_people_count - prev.people_count

        if people_delta > 0:
            change.changed = True
            change.people_delta = people_delta
            change.new_persons = curr_persons  # can't tell which are new without ReID
            change.event_type = "person_appeared"
            change.description = f"{people_delta} person(s) appeared"

        elif people_delta < 0:
            change.changed = True
            change.people_delta = people_delta
            change.left_persons = prev.persons
            change.event_type = "person_left"
            change.description = f"{abs(people_delta)} person(s) left"

        # ── Vehicle changes ──
        curr_vehicle_set = set(_vehicle_key(v) for v in curr_vehicles)
        prev_vehicle_set = set(_vehicle_key(v) for v in prev.vehicles)

        new_vehicles = curr_vehicle_set - prev_vehicle_set
        left_vehicles = prev_vehicle_set - curr_vehicle_set

        if new_vehicles:
            change.changed = True
            change.new_vehicles = [
                v for v in curr_vehicles if _vehicle_key(v) in new_vehicles
            ]
            if not change.event_type or change.event_type == "none":
                change.event_type = "vehicle_arrived"
            descs = [f"{_vehicle_key(v)}" for v in change.new_vehicles]
            change.description += (
                "; " if change.description else ""
            ) + f"Vehicle arrived: {', '.join(descs)}"

        if left_vehicles:
            change.changed = True
            change.left_vehicles = [
                v for v in prev.vehicles if _vehicle_key(v) in left_vehicles
            ]
            if not change.event_type or change.event_type == "none":
                change.event_type = "vehicle_left"
            descs = [f"{_vehicle_key(v)}" for v in change.left_vehicles]
            change.description += (
                "; " if change.description else ""
            ) + f"Vehicle left: {', '.join(descs)}"

        # NOTE: We intentionally do NOT compare VLM descriptions for change detection.
        # VLM uses different wording each time for the same scene, causing false positives.
        # Only entity-level changes (people count, vehicle set) trigger events.

        # Update state
        self._prev_state = SceneState(
            persons=curr_persons,
            vehicles=curr_vehicles,
            people_count=curr_people_count,
            description=current_description,
        )

        if not change.changed:
            change.description = "No change"

        return change

    @property
    def idle_cycles(self) -> int:
        """Number of consecutive cycles with no motion."""
        return self._no_change_count


def _vehicle_key(v: dict) -> str:
    """Create a dedup key for a vehicle."""
    vtype = v.get("type", "car").lower()
    color = v.get("color", "").lower()
    brand = v.get("brand", "").lower()
    return f"{color} {brand} {vtype}".strip()
