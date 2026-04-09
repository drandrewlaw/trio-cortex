from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from cortex.inference.base import select_device

logger = logging.getLogger("trio.inference.yolo")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

YOLO_PT_PATH = os.environ.get(
    "TRIO_YOLO_MODEL",
    str(_PROJECT_ROOT / "models" / "yolov10n.pt"),
)
YOLO_CONFIDENCE = 0.25

TRACKED_CLASS_IDS = {0, 1, 2, 3, 5, 7, 16, 17}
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
VEHICLE_CLASSES = ("car", "bus", "truck", "motorcycle")


@dataclass(slots=True)
class DetectionBox:
    class_name: str
    bbox: tuple[int, int, int, int]
    confidence: float

    def to_payload(self) -> dict[str, object]:
        return {
            "class": self.class_name,
            "bbox": list(self.bbox),
            "confidence": round(self.confidence, 3),
        }


@dataclass(slots=True)
class DetectResult:
    by_class: dict[str, int] = field(default_factory=dict)
    detections: list[DetectionBox] = field(default_factory=list)
    elapsed_ms: int = 0

    @property
    def people_count(self) -> int:
        return self.by_class.get("person", 0)

    @property
    def vehicle_count(self) -> int:
        return sum(self.by_class.get(name, 0) for name in VEHICLE_CLASSES)

    def to_payload(self) -> dict[str, object]:
        return {
            "people_count": self.people_count,
            "vehicle_count": self.vehicle_count,
            "by_class": dict(self.by_class),
            "crops_b64": [box.to_payload() for box in self.detections],
            "elapsed_ms": self.elapsed_ms,
        }


class YoloRuntime:
    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._error: str | None = None
        self._caller_counts: dict[str, int] = {}

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def error(self) -> str | None:
        return self._error

    def ensure_loaded(self):
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from ultralytics import YOLO

                model = YOLO(YOLO_PT_PATH)
                device = select_device()
                model.to(device)
                self._model = model
                self._error = None
                logger.info("YOLO loaded on %s: %s", device, YOLO_PT_PATH)
                return self._model
            except Exception as exc:
                self._error = str(exc)
                raise RuntimeError(f"YOLO unavailable: {exc}") from exc

    def detect(self, frame_bgr: np.ndarray, caller_tag: str = "") -> DetectResult:

        model = self.ensure_loaded()
        t0 = time.time()
        with self._infer_lock:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_infer = time.time()
            results = model(
                frame_bgr,
                conf=YOLO_CONFIDENCE,
                classes=list(TRACKED_CLASS_IDS),
                verbose=False,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            gpu_ms = (time.time() - t_infer) * 1000
        result = results[0]

        by_class: dict[str, int] = {}
        detections: list[DetectionBox] = []
        boxes = result.boxes
        for index in range(len(boxes)):
            class_id = int(boxes.cls[index])
            class_name = COCO_CLASSES.get(class_id, f"class_{class_id}")
            by_class[class_name] = by_class.get(class_name, 0) + 1
            x1, y1, x2, y2 = boxes.xyxy[index].int().tolist()
            detections.append(
                DetectionBox(
                    class_name=class_name,
                    bbox=(x1, y1, x2, y2),
                    confidence=float(boxes.conf[index]),
                )
            )

        total_ms = (time.time() - t0) * 1000
        logger.debug(
            "YOLO detect: gpu=%.0fms total=%.0fms detections=%d caller=%s",
            gpu_ms,
            total_ms,
            len(detections),
            caller_tag,
        )

        return DetectResult(
            by_class=by_class,
            detections=detections,
            elapsed_ms=int(total_ms),
        )


def _get_yolo_runtime() -> YoloRuntime:
    from cortex.inference.runtime import get_inference_runtime

    return get_inference_runtime().yolo


def init_yolo():
    try:
        _get_yolo_runtime().ensure_loaded()
    except Exception:
        logger.debug(
            "init_yolo() skipped — shared runtime not available", exc_info=True
        )


def detect(frame_bgr: np.ndarray) -> dict:
    try:
        result = _get_yolo_runtime().detect(frame_bgr).to_payload()
        by_class = result.get("by_class", {})
        people = result.get("people_count", by_class.get("person", 0))
        vehicles = result.get(
            "vehicle_count",
            sum(by_class.get(c, 0) for c in VEHICLE_CLASSES),
        )
        return {
            "people_count": people,
            "vehicle_count": vehicles,
            "by_class": dict(by_class),
            "crops_b64": result.get("crops_b64", []),
            "velocity": 0,
            "confidence": 0,
        }
    except Exception as e:
        logger.warning("Shared YOLO detect failed: %s", e)
        return {
            "people_count": 0,
            "vehicle_count": 0,
            "by_class": {},
            "crops_b64": [],
            "velocity": 0,
            "confidence": 0,
        }


def detect_with_crops(frame_bgr: np.ndarray, pad_ratio: float = 0.15) -> dict:
    result = detect(frame_bgr)
    result["crops"] = result.get("crops_b64", [])
    return result
