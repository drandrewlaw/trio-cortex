#!/usr/bin/env python3
"""Frozen evaluation harness for Trio Cortex autoresearch.

DEPRECATED: This eval script relies on in-process VLM via cortex.describer.VLMDescriber,
which has been removed. The pipeline now uses HTTP-based inference via trio-core.
This file is retained for reference only and will not run without the removed modules.

To evaluate pipeline quality, use the HTTP-based vlm_client against a running
trio-core inference service instead.

NEVER MODIFY THIS FILE — it is the source of truth.

Loads ground_truth.json, runs the pipeline on each frame,
and produces a single scalar score (Entity Accuracy 0-100).

Usage:
    python autoresearch/run_eval.py [--config config.json] [--verbose]
"""

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

# Add trio-core and trio-cortex to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "trio-core" / "src"))
sys.path.insert(
    0, str(Path(__file__).parent.parent)
)  # trio-cortex root for cortex package

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("eval")

EVAL_DIR = Path(__file__).parent / "eval"
FRAMES_DIR = EVAL_DIR / "frames"
GROUND_TRUTH = EVAL_DIR / "ground_truth.json"


@dataclass
class EvalResult:
    total_score: float
    people_accuracy: float
    vehicle_accuracy: float
    detail_accuracy: float
    speed_score: float
    avg_seconds: float
    frames_evaluated: int
    per_frame: list  # detailed per-frame results


# ---------------------------------------------------------------------------
# Scoring functions
# ---------------------------------------------------------------------------


def score_people(detected: dict, gt_people: list, gt_count: int) -> float:
    """Score people detection accuracy. 100 if count matches, partial otherwise."""
    detected_count = detected.get("people_count", 0)
    if gt_count == 0 and detected_count == 0:
        return 100.0
    if gt_count == 0:
        return max(0, 100 - detected_count * 50)  # penalty for false positives
    # Partial credit based on count accuracy
    diff = abs(detected_count - gt_count)
    return max(0, 100 - diff * 40)  # 40 points per person off


def score_vehicles(detected: dict, gt_vehicles: list, gt_count: int) -> float:
    """Score vehicle detection accuracy."""
    det_vehicles = detected.get("vehicles", [])
    det_count = len(det_vehicles) if det_vehicles else detected.get("vehicle_count", 0)

    if gt_count == 0 and det_count == 0:
        return 100.0
    if gt_count == 0:
        return max(0, 100 - det_count * 30)

    # Count accuracy (60% weight)
    count_diff = abs(det_count - gt_count)
    count_score = max(0, 100 - count_diff * 25)

    # Type accuracy (40% weight) — check if detected types match ground truth
    type_score = 0
    if det_vehicles and gt_vehicles:
        gt_types = {v.get("type", "").lower() for v in gt_vehicles}
        det_types = set()
        for v in det_vehicles:
            t = v.get("type", "").lower()
            if t:
                det_types.add(t)
        if gt_types:
            overlap = len(gt_types & det_types)
            type_score = (overlap / len(gt_types)) * 100
    elif gt_count == det_count:
        type_score = 50  # count right but no type info

    return 0.6 * count_score + 0.4 * type_score


def score_details(detected: dict, gt: dict) -> float:
    """Score fine-grained details: vehicle make/model/color identification."""
    det_vehicles = detected.get("vehicles", [])
    gt_vehicles = gt.get("vehicles", [])

    if not gt_vehicles:
        return 100.0 if not det_vehicles else 50.0

    scores = []
    for gt_v in gt_vehicles:
        best = 0
        gt_color = gt_v.get("color", "").lower()
        gt_make = gt_v.get("make", "").lower()
        gt_type = gt_v.get("type", "").lower()

        for det_v in det_vehicles:
            s = 0
            det_color = det_v.get("color", "").lower()
            det_make = det_v.get("make", det_v.get("brand", "")).lower()
            det_type = det_v.get("type", "").lower()

            # Color match (30 points)
            if gt_color and det_color and gt_color in det_color:
                s += 30
            elif gt_color and det_color:
                s += 10  # partial for any color

            # Make match (40 points)
            if gt_make and gt_make != "unknown":
                if det_make and gt_make in det_make:
                    s += 40
                elif det_make and det_make != "unknown":
                    s += 5  # at least tried
            else:
                s += 20  # GT is unknown, give partial credit

            # Type match (30 points)
            if gt_type and det_type:
                if gt_type == det_type:
                    s += 30
                elif _type_similar(gt_type, det_type):
                    s += 15

            best = max(best, s)
        scores.append(best)

    return sum(scores) / len(scores) if scores else 0


def _type_similar(a: str, b: str) -> bool:
    """Check if two vehicle types are similar."""
    groups = [
        {"sedan", "car", "coupe", "hatchback"},
        {"suv", "crossover"},
        {"truck", "pickup"},
        {"van", "minivan"},
    ]
    for g in groups:
        if a in g and b in g:
            return True
    return False


# ---------------------------------------------------------------------------
# Main eval
# ---------------------------------------------------------------------------


def run_eval(config: dict | None = None, verbose: bool = False) -> EvalResult:
    """Run evaluation on frozen frames against ground truth."""

    # Load ground truth
    if not GROUND_TRUTH.exists():
        logger.error("Ground truth not found: %s", GROUND_TRUTH)
        sys.exit(1)

    gt_data = json.loads(GROUND_TRUTH.read_text())
    logger.info("Loaded %d ground truth frames", len(gt_data))

    # Initialize pipeline components
    from cortex.detector import init_detector, detect_with_crops
    from cortex.describer import VLMDescriber

    init_detector()

    # YOLO config overrides: no-op under shared-service-only architecture.
    # YOLO confidence is configured on the shared inference service, not in cortex.

    # VLM model override
    vlm_model = config.get("vlm_model") if config else None
    describer = VLMDescriber(model=vlm_model) if vlm_model else VLMDescriber()
    describer.load()

    scores = []
    timings = []
    per_frame = []

    for i, gt_entry in enumerate(gt_data):
        frame_name = gt_entry["frame"]
        frame_path = FRAMES_DIR / frame_name
        if not frame_path.exists():
            logger.warning("Frame not found: %s, skipping", frame_path)
            continue

        gt = gt_entry["ground_truth"]
        t0 = time.time()

        # Load frame
        frame_bgr = cv2.imread(str(frame_path))
        if frame_bgr is None:
            logger.warning("Failed to read: %s", frame_path)
            continue

        # Run YOLO with crops (config overrides)
        pad_ratio = config.get("pad_ratio", 0.15) if config else 0.15
        yolo_result = detect_with_crops(frame_bgr, pad_ratio=pad_ratio)
        crops = yolo_result.get("crops", [])

        # Run VLM crop-then-describe (config overrides)
        max_crops = config.get("max_crops", 5) if config else 5
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_chw = frame_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        desc, entities = describer.describe(
            frame_chw, f"frame_{i}", crops=crops, max_crops=max_crops
        )
        entities = entities or {}

        elapsed = time.time() - t0
        timings.append(elapsed)

        # Score
        p_score = score_people(entities, gt.get("people", []), gt["people_count"])
        v_score = score_vehicles(entities, gt.get("vehicles", []), gt["vehicle_count"])
        d_score = score_details(entities, gt)

        scores.append(
            {
                "people": p_score,
                "vehicles": v_score,
                "details": d_score,
            }
        )

        frame_result = {
            "frame": frame_name,
            "category": gt_entry.get("category", ""),
            "people_score": round(p_score, 1),
            "vehicle_score": round(v_score, 1),
            "detail_score": round(d_score, 1),
            "seconds": round(elapsed, 1),
            "detected": {
                "people": entities.get("people_count", 0),
                "vehicles": len(entities.get("vehicles", [])),
                "description": desc[:100] if desc else "",
            },
            "expected": {
                "people": gt["people_count"],
                "vehicles": gt["vehicle_count"],
            },
        }
        per_frame.append(frame_result)

        if verbose:
            status = "OK" if p_score >= 80 and v_score >= 80 else "MISS"
            logger.info(
                "[%d/%d] %s %s | people=%d/%d (%.0f) vehicles=%d/%d (%.0f) detail=%.0f | %.1fs",
                i + 1,
                len(gt_data),
                status,
                frame_name,
                entities.get("people_count", 0),
                gt["people_count"],
                p_score,
                len(entities.get("vehicles", [])),
                gt["vehicle_count"],
                v_score,
                d_score,
                elapsed,
            )

    if not scores:
        logger.error("No frames evaluated!")
        return EvalResult(0, 0, 0, 0, 0, 0, 0, [])

    # Aggregate
    avg_people = sum(s["people"] for s in scores) / len(scores)
    avg_vehicles = sum(s["vehicles"] for s in scores) / len(scores)
    avg_details = sum(s["details"] for s in scores) / len(scores)
    avg_time = sum(timings) / len(timings)

    # Speed score: 100 at 0s, 0 at 120s, linear
    speed_score = max(0, min(100, 100 - (avg_time / 120 * 100)))

    total = (
        0.4 * avg_people + 0.3 * avg_vehicles + 0.2 * avg_details + 0.1 * speed_score
    )

    result = EvalResult(
        total_score=round(total, 2),
        people_accuracy=round(avg_people, 2),
        vehicle_accuracy=round(avg_vehicles, 2),
        detail_accuracy=round(avg_details, 2),
        speed_score=round(speed_score, 2),
        avg_seconds=round(avg_time, 2),
        frames_evaluated=len(scores),
        per_frame=per_frame,
    )

    # Print summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("  EVAL RESULT")
    logger.info("=" * 60)
    logger.info("  Total Score:      %.1f / 100", result.total_score)
    logger.info("  People Accuracy:  %.1f%%", result.people_accuracy)
    logger.info("  Vehicle Accuracy: %.1f%%", result.vehicle_accuracy)
    logger.info("  Detail Accuracy:  %.1f%%", result.detail_accuracy)
    logger.info(
        "  Speed Score:      %.1f%% (avg %.1fs/frame)",
        result.speed_score,
        result.avg_seconds,
    )
    logger.info("  Frames Evaluated: %d", result.frames_evaluated)
    logger.info("=" * 60)

    return result


def main():
    parser = argparse.ArgumentParser(description="Trio Cortex Frozen Evaluation")
    parser.add_argument("--config", type=str, help="Config JSON override")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--output", "-o", type=str, help="Save results to JSON file")
    args = parser.parse_args()

    config = None
    if args.config:
        config = json.loads(Path(args.config).read_text())

    result = run_eval(config=config, verbose=args.verbose)

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(json.dumps(asdict(result), indent=2, ensure_ascii=False))
        logger.info("Results saved to %s", out_path)


if __name__ == "__main__":
    main()
