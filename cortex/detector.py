"""YOLO object detection — accurate counting parallel to VLM.

Uses trio-core's PeopleCounter (YOLO v10n + ByteTrack + Kalman)
for precise person/vehicle counting. Runs in ~50ms, doesn't conflict
with VLM's ~33s inference.

Results are merged with VLM's semantic descriptions.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger("trio.detector")

# Path to YOLO model
MODEL_PATH = str(
    Path(__file__).parent.parent.parent
    / "trio-core"
    / "models"
    / "yolov10n"
    / "onnx"
    / "model.onnx"
)

_counter = None


def init_yolo():
    """Initialize YOLO detector (lazy, first call only)."""
    global _counter
    if _counter is not None:
        return

    sys.path.insert(0, str(Path(__file__).parent.parent.parent / "trio-core" / "src"))
    try:
        from trio_core.counter import PeopleCounter

        _counter = PeopleCounter(model_path=MODEL_PATH)
        logger.info(
            "YOLO detector initialized (tiled=%s, confidence=%s, correction=%.2f)",
            _counter._tiled,
            _counter.detector.confidence,
            _counter.correction_factor,
        )
    except Exception as e:
        logger.warning("YOLO init failed: %s (counting will use VLM only)", e)


def detect(frame_bgr: np.ndarray) -> dict:
    """Run YOLO detection on a BGR frame. Returns counts + class breakdown.

    Args:
        frame_bgr: OpenCV BGR frame (H, W, 3) uint8

    Returns:
        {"people_count": int, "vehicle_count": int, "by_class": {"person": N, "car": N, ...},
         "velocity": float, "confidence": float}
    """
    if _counter is None:
        init_yolo()

    if _counter is None:
        return {
            "people_count": 0,
            "vehicle_count": 0,
            "by_class": {},
            "velocity": 0,
            "confidence": 0,
        }

    try:
        result = _counter.process(frame_bgr)
        by_class = result.by_class
        people = by_class.get("person", 0)
        vehicles = sum(
            by_class.get(k, 0) for k in ["car", "bus", "truck", "motorcycle"]
        )

        return {
            "people_count": people,
            "vehicle_count": vehicles,
            "by_class": dict(by_class),
            "velocity": round(result.velocity, 2),
            "confidence": round(result.kalman_confidence, 3),
            "raw_detections": result.raw_count,
        }
    except Exception as e:
        logger.warning("YOLO detect failed: %s", e)
        return {
            "people_count": 0,
            "vehicle_count": 0,
            "by_class": {},
            "velocity": 0,
            "confidence": 0,
        }


# COCO class names for the classes we care about
_COCO_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    16: "dog",
    17: "cat",
}


def detect_with_crops(frame_bgr: np.ndarray, pad_ratio: float = 0.15) -> dict:
    """Run YOLO and return counts + cropped images of each detection.

    Returns dict with keys: people_count, vehicle_count, by_class,
    crops: list of {"class": str, "crop": np.ndarray, "bbox": (x1,y1,x2,y2), "confidence": float}
    """
    if _counter is None:
        init_yolo()
    if _counter is None:
        return {"people_count": 0, "vehicle_count": 0, "by_class": {}, "crops": []}

    try:
        det = _counter.detector
        if _counter._tiled:
            xyxy, confs, cids = det.detect_tiled(frame_bgr)
        else:
            xyxy, confs, cids = det.detect(frame_bgr)

        h, w = frame_bgr.shape[:2]
        by_class = {}
        crops = []
        for i in range(len(xyxy)):
            cid = int(cids[i])
            name = _COCO_NAMES.get(cid, f"class_{cid}")
            by_class[name] = by_class.get(name, 0) + 1

            x1, y1, x2, y2 = xyxy[i].astype(int)
            # Add padding
            pw = int((x2 - x1) * pad_ratio)
            ph = int((y2 - y1) * pad_ratio)
            cx1 = max(0, x1 - pw)
            cy1 = max(0, y1 - ph)
            cx2 = min(w, x2 + pw)
            cy2 = min(h, y2 + ph)
            crop = frame_bgr[cy1:cy2, cx1:cx2].copy()

            crops.append(
                {
                    "class": name,
                    "crop": crop,
                    "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    "confidence": float(confs[i]),
                }
            )

        people = by_class.get("person", 0)
        vehicles = sum(
            by_class.get(k, 0) for k in ["car", "bus", "truck", "motorcycle"]
        )

        return {
            "people_count": people,
            "vehicle_count": vehicles,
            "by_class": dict(by_class),
            "crops": crops,
        }
    except Exception as e:
        logger.warning("YOLO detect_with_crops failed: %s", e)
        return {"people_count": 0, "vehicle_count": 0, "by_class": {}, "crops": []}
