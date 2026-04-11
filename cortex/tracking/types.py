"""TrackedEntity dataclass and distance utility."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class TrackedEntity:
    """A persistent entity tracked across observations."""

    entity_id: str  # "ent_a1b2c3"
    camera_id: str
    entity_type: str  # "vehicle" or "person"
    appearance_key: str  # "black_tesla_model_y_suv"
    user_label: str | None = None  # "MY_CAR" (set by user)
    display_name: str = ""  # user_label or formatted appearance_key
    spatial_cluster: tuple[float, float] = (0.0, 0.0)  # avg centroid (x, y)
    spatial_history: list[tuple[float, float]] = field(default_factory=list)
    first_seen: str = ""  # ISO timestamp
    last_seen: str = ""
    times_seen: int = 0
    is_regular: bool = False  # seen >= 5 times
    visit_timestamps: list[str] = field(default_factory=list)
    confidence: float = 0.0  # last match confidence
    notes: str = ""  # user notes

    def __post_init__(self):
        if not self.display_name:
            self.display_name = self._compute_display_name()

    def _compute_display_name(self) -> str:
        """Compute display name from user_label or appearance_key."""
        if self.user_label:
            return self.user_label
        return self.appearance_key.replace("_", " ").title()

    def update_display_name(self):
        """Recompute display name (call after setting user_label)."""
        self.display_name = self._compute_display_name()


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Euclidean distance between two 2D points."""
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)
