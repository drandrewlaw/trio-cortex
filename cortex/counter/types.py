from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

COCO_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    16: "dog",
    17: "cat",
}
TRACKED_CLASS_IDS = set(COCO_CLASSES.keys())

_CLASS_NAME_TO_ID: dict[str, int] = {v: k for k, v in COCO_CLASSES.items()}


@dataclass
class CropInfo:
    track_id: int
    class_name: str
    bbox: tuple[int, int, int, int]
    confidence: float
    crop: np.ndarray | None = None


@dataclass
class CountResult:
    people_in: int = 0
    people_out: int = 0
    total_in: int = 0
    total_out: int = 0
    current_count: int = 0
    detections: int = 0
    by_class: dict[str, int] = field(default_factory=dict)
    new_track_ids: list[int] = field(default_factory=list)
    new_crops: list[CropInfo] = field(default_factory=list)
    velocity: float = 0.0
    kalman_confidence: float = 1.0
    raw_count: int = 0
