"""License Plate Recognition (LPR) for vehicle observations.

When YOLO detects a vehicle, this module crops the likely plate region
and runs OCR to extract the plate number.

Uses EasyOCR (Apache 2.0) for text recognition.
"""

from __future__ import annotations

import logging
import re
import numpy as np

logger = logging.getLogger("cortex.lpr")

# Lazy-loaded OCR reader
_reader = None


def _get_reader():
    """Get or create EasyOCR reader (lazy init, ~2s first load)."""
    global _reader
    if _reader is None:
        import easyocr

        _reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        logger.info("EasyOCR loaded for LPR")
    return _reader


def _is_plate_text(text: str) -> bool:
    """Check if text looks like a license plate (letters + numbers, 4-8 chars)."""
    clean = re.sub(r"[^A-Z0-9]", "", text.upper())
    if len(clean) < 3 or len(clean) > 9:
        return False
    has_letter = any(c.isalpha() for c in clean)
    has_digit = any(c.isdigit() for c in clean)
    return has_letter and has_digit


def detect_plate(vehicle_crop: np.ndarray) -> str | None:
    """Detect and read license plate from a vehicle crop image.

    Args:
        vehicle_crop: BGR image of a detected vehicle (cropped from full frame)

    Returns:
        Plate text (e.g., "ABC1234") or None if not found/readable
    """
    if vehicle_crop is None or vehicle_crop.size == 0:
        return None

    h, w = vehicle_crop.shape[:2]
    if h < 30 or w < 50:
        return None

    # Focus on bottom half of vehicle crop (where plates usually are)
    plate_region = vehicle_crop[h // 2 :, :]

    # Also try bottom third for tighter crop
    plate_region_tight = vehicle_crop[2 * h // 3 :, :]

    reader = _get_reader()

    best_plate = None
    best_confidence = 0.0

    # Try tightest crop first, stop on high-confidence match
    for region in [plate_region_tight, plate_region]:
        if region.size == 0 or region.shape[0] < 15 or region.shape[1] < 30:
            continue
        try:
            results = reader.readtext(region, detail=1, paragraph=False)
        except Exception as e:
            logger.warning("OCR error: %s", e)
            continue

        for entry in results:
            if len(entry) < 3:
                continue
            _, text, conf = entry[:3]
            clean = re.sub(r"[^A-Z0-9]", "", text.upper())
            if _is_plate_text(clean) and conf > best_confidence and conf > 0.3:
                best_plate = clean
                best_confidence = conf
                if conf > 0.7:
                    break  # high confidence, stop early
        if best_plate and best_confidence > 0.7:
            break  # no need to try wider crop

    if best_plate:
        logger.info("LPR detected: %s (confidence: %.2f)", best_plate, best_confidence)

    return best_plate


def detect_plates_from_yolo(
    frame_bgr: np.ndarray, detections: list[dict]
) -> dict[str, str]:
    """Run LPR on all vehicle detections from YOLO.

    Args:
        frame_bgr: Full camera frame (BGR)
        detections: YOLO detection results with bbox and class info

    Returns:
        Dict mapping detection index to plate text: {0: "ABC1234", 2: "XYZ789"}
    """
    vehicle_classes = {"car", "truck", "bus", "motorcycle"}
    plates = {}

    h, w = frame_bgr.shape[:2]

    for i, det in enumerate(detections):
        cls = det.get("class", det.get("label", ""))
        if cls not in vehicle_classes:
            continue

        bbox = det.get("bbox", det.get("xyxy", []))
        if len(bbox) != 4:
            continue

        x1, y1, x2, y2 = [int(v) for v in bbox]
        # Add small padding
        pad = 5
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(w, x2 + pad), min(h, y2 + pad)

        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        plate = detect_plate(crop)
        if plate:
            plates[i] = plate

    return plates
