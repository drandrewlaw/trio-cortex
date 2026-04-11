"""Cloud-assisted counting calibration.

Uses a cloud vision model (Gemini) to produce ground truth counts
on a few sample frames, then calibrates the YOLO correction factor.

Cost: ~$0.01 per frame (Gemini Flash vision)
Usage: 5 frames on setup + 1 frame every 4-6 hours = ~$1.20/camera/month

Flow:
    1. capture_calibration_frames() — grab N frames from camera
    2. get_cloud_counts() — send to Gemini for accurate counting
    3. compute_correction() — compare cloud vs YOLO, derive factor
    4. apply correction factor
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import cv2
import numpy as np

logger = logging.getLogger("cortex.calibration")

GEMINI_MODEL = "gemini-2.0-flash"

# Prompt designed for accurate counting — tell the model to be systematic
COUNT_PROMPT = (
    "Count the EXACT number of people visible in this image. "
    "Be systematic: scan left to right, top to bottom. "
    "Count partially visible people too. "
    "Reply with ONLY a single integer number, nothing else. "
    "Example: 23"
)


@dataclass
class CalibrationResult:
    """Result of a calibration run."""

    correction_factor: float
    cloud_counts: list[int]
    yolo_counts: list[int]
    frames_used: int
    cloud_model: str
    avg_cloud: float
    avg_yolo: float
    confidence: float  # 0-1, based on consistency of ratio across frames


def get_cloud_count(frame_bgr: np.ndarray, api_key: str | None = None) -> int | None:
    """Send a frame to Gemini and get an accurate people count.

    Cost: ~$0.01 per call (Gemini Flash vision input pricing).
    Returns None if the API call fails.
    """
    try:
        from cortex.llm import llm_complete_vision

        # Convert BGR frame to JPEG bytes
        _, jpeg = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        image_bytes = jpeg.tobytes()

        text = llm_complete_vision(
            COUNT_PROMPT,
            image_bytes,
            temperature=0.1,
            max_tokens=10,
        ).strip()
        nums = re.findall(r"\d+", text)
        if nums:
            count = int(nums[0])
            logger.info("Cloud count: %d (raw response: %r)", count, text)
            return count
        else:
            logger.warning("Cloud returned non-numeric: %r", text)
            return None

    except Exception as e:
        logger.error("Cloud counting failed: %s", e)
        return None


def calibrate_counter(
    detect_fn_or_counter,
    frames: list[np.ndarray],
    api_key: str | None = None,
) -> CalibrationResult:
    """Run calibration: compare cloud counts vs YOLO counts on sample frames.

    Args:
        detect_fn_or_counter: Either a PeopleCounter instance (cortex.counter)
                              or a callable that takes a BGR frame and returns
                              a dict with at least {"people_count": int, "by_class": dict}.
        frames: list of BGR frames to calibrate on (recommend 3-5)
        api_key: Gemini API key (or from env)

    Returns:
        CalibrationResult with the computed correction factor
    """
    from cortex.counter import PeopleCounter

    is_people_counter = isinstance(detect_fn_or_counter, PeopleCounter)

    def _get_yolo_count(counter_or_fn, frame: np.ndarray) -> int:
        if is_people_counter:
            counter_or_fn._seen_ids.clear()
            counter_or_fn._tracker = None
            counter_or_fn._initialized = False
            counter_or_fn._recent_raw_counts.clear()
            counter_or_fn._kalman = None
            result = counter_or_fn.process(frame)
            return result.by_class.get("person", 0)
        result = counter_or_fn(frame)
        return result.get("people_count", result.get("by_class", {}).get("person", 0))

    cloud_counts: list[int] = []
    yolo_counts: list[int] = []

    for i, frame in enumerate(frames):
        cloud = get_cloud_count(frame, api_key)
        if cloud is None or cloud == 0:
            continue

        yolo = _get_yolo_count(detect_fn_or_counter, frame)

        if yolo == 0:
            logger.info("Frame %d: cloud=%d, YOLO=0 (skipped for ratio)", i, cloud)
            continue

        cloud_counts.append(cloud)
        yolo_counts.append(yolo)
        logger.info(
            "Frame %d: cloud=%d, YOLO=%d, ratio=%.2f", i, cloud, yolo, cloud / yolo
        )

    if len(cloud_counts) < 2:
        logger.warning(
            "Not enough valid calibration samples (%d). Using factor 1.0",
            len(cloud_counts),
        )
        return CalibrationResult(
            correction_factor=1.0,
            cloud_counts=cloud_counts,
            yolo_counts=yolo_counts,
            frames_used=len(cloud_counts),
            cloud_model=GEMINI_MODEL,
            avg_cloud=0,
            avg_yolo=0,
            confidence=0,
        )

    # Compute correction factor as median ratio
    ratios = [c / y for c, y in zip(cloud_counts, yolo_counts)]
    ratios.sort()
    mid = len(ratios) // 2
    correction_factor = ratios[mid]  # median is robust to outliers

    # Confidence: how consistent are the ratios? (lower std = higher confidence)
    std = float(np.std(ratios))
    mean = float(np.mean(ratios))
    cv = std / mean if mean > 0 else 1.0  # coefficient of variation
    confidence = max(0, min(1, 1.0 - cv))  # 1.0 = perfectly consistent

    logger.info(
        "Calibration complete: factor=%.2fx, confidence=%.0f%%, "
        "cloud_avg=%.1f, yolo_avg=%.1f, %d frames",
        correction_factor,
        confidence * 100,
        np.mean(cloud_counts),
        np.mean(yolo_counts),
        len(cloud_counts),
    )

    if is_people_counter:
        detect_fn_or_counter.correction_factor = correction_factor

    return CalibrationResult(
        correction_factor=round(correction_factor, 3),
        cloud_counts=cloud_counts,
        yolo_counts=yolo_counts,
        frames_used=len(cloud_counts),
        cloud_model=GEMINI_MODEL,
        avg_cloud=round(float(np.mean(cloud_counts)), 1),
        avg_yolo=round(float(np.mean(yolo_counts)), 1),
        confidence=round(confidence, 3),
    )
