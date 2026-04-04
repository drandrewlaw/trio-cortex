"""VLM A/B Comparison: Qwen2.5-VL-3B-4bit vs Qwen3-VL-8B-4bit

Quantitative eval on 20 frames from 4 cameras.
Metrics: hallucination rate, entity richness, latency, JSON compliance, static scene accuracy.

Usage:
    # Step 1: Run with current model (3B)
    python scripts/eval_vlm_compare.py --model-tag 3B

    # Step 2: Restart API server with TRIO_MODEL=mlx-community/Qwen3-VL-8B-Instruct-4bit
    # Step 3: Run again
    python scripts/eval_vlm_compare.py --model-tag 8B

    # Step 4: Compare results
    python scripts/eval_vlm_compare.py --compare
"""

import argparse
import base64
import json
import os
import re
import time
from pathlib import Path

import httpx

FRAME_DIR = Path(__file__).parent.parent.parent / "trio-core" / "data" / "frames"
RESULTS_DIR = Path(__file__).parent.parent / "experiments" / "vlm_compare"
API_URL = os.environ.get("TRIO_INFERENCE_URL", "http://localhost:11565")

# Standard surveillance prompt (same one pipeline uses)
PROMPT = """Analyze this security camera frame. Respond in JSON:
{"people_count":N,"vehicle_count":N,"persons":[{"age_group":"...","gender":"...","clothing":"...","action":"...","items_carried":"..."}],"vehicles":[{"type":"...","color":"...","make":"...","action":"..."}],"scene_type":"...","activity_level":"quiet|moderate|busy"}"""

STATIC_PROMPT = """Has anything changed in this scene compared to a typical view? If nothing notable, say "No change from normal state." Otherwise describe what is different."""


def select_frames() -> list[dict]:
    """Select 20 eval frames: 5 per camera, diverse scenarios."""
    frames = []
    for cam in ["cam_timessquare", "cam_taipei", "cam_bikeshop", "cam_home_front"]:
        cam_dir = FRAME_DIR / cam
        if not cam_dir.exists():
            print(f"  Warning: {cam_dir} not found")
            continue

        jpgs = sorted(cam_dir.glob("obs_*.jpg"), key=os.path.getmtime, reverse=True)
        if not jpgs:
            continue

        # Pick 5 evenly spaced frames (diverse time coverage)
        n = len(jpgs)
        if n >= 5:
            indices = [int(i * n / 5) for i in range(5)]
        else:
            indices = list(range(n))

        for idx in indices:
            f = jpgs[idx]
            size = f.stat().st_size
            if size < 1000:
                continue
            frames.append(
                {
                    "path": str(f),
                    "camera": cam,
                    "filename": f.name,
                    "size_kb": round(size / 1024, 1),
                    "type": "static" if cam == "cam_home_front" else "dynamic",
                }
            )

    print(
        f"Selected {len(frames)} frames from {len(set(f['camera'] for f in frames))} cameras"
    )
    return frames


def run_inference(frame_path: str, prompt: str) -> tuple[str, float, dict]:
    """Send frame to VLM API, return (text, latency_ms, raw_response)."""
    with open(frame_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    t0 = time.time()
    try:
        resp = httpx.post(
            f"{API_URL}/api/inference/describe",
            json={"image_b64": b64, "prompt": prompt},
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        latency = (time.time() - t0) * 1000
        text = data.get("text", data.get("description", ""))
        return text, latency, data
    except Exception as e:
        latency = (time.time() - t0) * 1000
        return f"ERROR: {e}", latency, {}


def get_yolo_counts(frame_path: str) -> tuple[int, int]:
    """Get YOLO ground truth for a frame."""
    with open(frame_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    try:
        resp = httpx.post(
            f"{API_URL}/api/inference/detect",
            json={"image_b64": b64},
            timeout=30,
        )
        data = resp.json()
        return data.get("people_count", 0), data.get("vehicle_count", 0)
    except Exception:
        return -1, -1


def score_result(
    text: str, yolo_people: int, yolo_vehicles: int, frame_type: str
) -> dict:
    """Score a single VLM result across all metrics."""
    scores = {}

    # 1. Hallucination: compare VLM counts vs YOLO
    vlm_people = -1
    vlm_vehicles = -1
    try:
        # Try JSON parse
        json_match = re.search(
            r'\{[^{}]*"people_count"\s*:\s*(\d+)[^{}]*"vehicle_count"\s*:\s*(\d+)', text
        )
        if json_match:
            vlm_people = int(json_match.group(1))
            vlm_vehicles = int(json_match.group(2))
        else:
            # Try "N people" pattern
            m = re.search(r"(\d+)\s*people", text, re.I)
            if m:
                vlm_people = int(m.group(1))
            m = re.search(r"(\d+)\s*vehicle", text, re.I)
            if m:
                vlm_vehicles = int(m.group(1))
    except Exception:
        pass

    if yolo_people >= 0 and vlm_people >= 0:
        people_error = abs(vlm_people - yolo_people)
        scores["people_error"] = people_error
        scores["people_hallucination"] = (
            1 if people_error > max(2, yolo_people * 0.5) else 0
        )
    if yolo_vehicles >= 0 and vlm_vehicles >= 0:
        vehicle_error = abs(vlm_vehicles - yolo_vehicles)
        scores["vehicle_error"] = vehicle_error
        scores["vehicle_hallucination"] = (
            1 if vehicle_error > max(2, yolo_vehicles * 0.5) else 0
        )

    # 2. Entity richness: count distinct attributes extracted
    entity_attrs = 0
    for attr in [
        "age",
        "gender",
        "clothing",
        "action",
        "items",
        "color",
        "make",
        "type",
        "jacket",
        "hoodie",
        "backpack",
        "helmet",
        "umbrella",
        "bag",
    ]:
        if attr.lower() in text.lower():
            entity_attrs += 1
    scores["entity_richness"] = entity_attrs

    # 3. JSON compliance
    try:
        # Find JSON block
        json_start = text.find("{")
        json_end = text.rfind("}") + 1
        if json_start >= 0 and json_end > json_start:
            parsed = json.loads(text[json_start:json_end])
            scores["json_valid"] = 1
            scores["has_persons_array"] = (
                1 if isinstance(parsed.get("persons"), list) else 0
            )
            scores["has_vehicles_array"] = (
                1 if isinstance(parsed.get("vehicles"), list) else 0
            )
        else:
            scores["json_valid"] = 0
            scores["has_persons_array"] = 0
            scores["has_vehicles_array"] = 0
    except json.JSONDecodeError:
        scores["json_valid"] = 0
        scores["has_persons_array"] = 0
        scores["has_vehicles_array"] = 0

    # 4. Static scene accuracy (for home camera)
    if frame_type == "static":
        no_change = any(
            p in text.lower()
            for p in ["no change", "no significant", "quiet", "empty", "nothing"]
        )
        scores["static_correct"] = 1 if no_change else 0

    # 5. Degenerate output detection
    scores["degenerate"] = 1 if len(set(text[:50])) <= 3 or "ERROR" in text else 0

    # 6. Response length
    scores["response_length"] = len(text)

    return scores


def run_eval(model_tag: str):
    """Run full eval and save results."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"  VLM EVAL: {model_tag}")
    print(f"{'=' * 60}\n")

    # Select frames
    frames = select_frames()
    if not frames:
        print("No frames found!")
        return

    results = []
    for i, frame in enumerate(frames):
        print(
            f"\n[{i + 1}/{len(frames)}] {frame['camera']}/{frame['filename']} ({frame['size_kb']}KB, {frame['type']})"
        )

        # YOLO ground truth
        yolo_p, yolo_v = get_yolo_counts(frame["path"])
        print(f"  YOLO: {yolo_p}p, {yolo_v}v")

        # VLM inference
        prompt = STATIC_PROMPT if frame["type"] == "static" else PROMPT
        text, latency, raw = run_inference(frame["path"], prompt)
        print(f"  VLM:  {latency:.0f}ms, {len(text)} chars")
        print(f"  Text: {text[:120]}...")

        # Score
        scores = score_result(text, yolo_p, yolo_v, frame["type"])
        print(
            f"  Score: richness={scores.get('entity_richness', 0)}, json={scores.get('json_valid', 0)}, "
            f"people_err={scores.get('people_error', '?')}, halluc={scores.get('people_hallucination', '?')}"
        )

        results.append(
            {
                "frame": frame,
                "yolo_people": yolo_p,
                "yolo_vehicles": yolo_v,
                "vlm_text": text,
                "latency_ms": latency,
                "scores": scores,
            }
        )

    # Save results
    out_path = RESULTS_DIR / f"results_{model_tag}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {out_path}")

    # Print summary
    print_summary(results, model_tag)


def print_summary(results: list, tag: str):
    """Print aggregate metrics."""
    n = len(results)
    latencies = [r["latency_ms"] for r in results]
    richness = [r["scores"].get("entity_richness", 0) for r in results]
    json_valid = [r["scores"].get("json_valid", 0) for r in results]
    people_err = [
        r["scores"]["people_error"] for r in results if "people_error" in r["scores"]
    ]
    halluc = [
        r["scores"].get("people_hallucination", 0)
        for r in results
        if "people_hallucination" in r["scores"]
    ]
    static = [
        r["scores"]["static_correct"]
        for r in results
        if "static_correct" in r["scores"]
    ]
    degen = [r["scores"].get("degenerate", 0) for r in results]

    print(f"\n{'=' * 60}")
    print(f"  SUMMARY: {tag} ({n} frames)")
    print(f"{'=' * 60}")
    print(
        f"  Latency:        avg {sum(latencies) / n:.0f}ms, median {sorted(latencies)[n // 2]:.0f}ms, max {max(latencies):.0f}ms"
    )
    print(f"  Entity richness: avg {sum(richness) / n:.1f} / 14 attributes")
    print(
        f"  JSON valid:      {sum(json_valid)}/{n} ({100 * sum(json_valid) / n:.0f}%)"
    )
    if people_err:
        print(
            f"  People count err: avg {sum(people_err) / len(people_err):.1f} (vs YOLO)"
        )
    if halluc:
        print(
            f"  Hallucination:   {sum(halluc)}/{len(halluc)} ({100 * sum(halluc) / len(halluc):.0f}%)"
        )
    if static:
        print(
            f"  Static correct:  {sum(static)}/{len(static)} ({100 * sum(static) / len(static):.0f}%)"
        )
    print(f"  Degenerate:      {sum(degen)}/{n}")
    print()


def compare():
    """Compare two model results side by side."""
    r3b_path = RESULTS_DIR / "results_3B.json"
    r8b_path = RESULTS_DIR / "results_8B.json"

    if not r3b_path.exists() or not r8b_path.exists():
        print("Need both results_3B.json and results_8B.json")
        print(
            f"Found: 3B={'YES' if r3b_path.exists() else 'NO'}, 8B={'YES' if r8b_path.exists() else 'NO'}"
        )
        return

    with open(r3b_path) as f:
        r3b = json.load(f)
    with open(r8b_path) as f:
        r8b = json.load(f)

    print(f"\n{'=' * 70}")
    print("  VLM COMPARISON: Qwen2.5-VL-3B-4bit vs Qwen3-VL-8B-4bit")
    print(f"{'=' * 70}\n")

    def agg(results, key):
        vals = [r["scores"][key] for r in results if key in r["scores"]]
        return sum(vals) / len(vals) if vals else 0

    def agg_sum(results, key):
        vals = [r["scores"][key] for r in results if key in r["scores"]]
        return sum(vals), len(vals)

    metrics = [
        ("Avg Latency (ms)", lambda r: sum(x["latency_ms"] for x in r) / len(r)),
        ("Entity Richness (/14)", lambda r: agg(r, "entity_richness")),
        ("JSON Valid (%)", lambda r: 100 * agg(r, "json_valid")),
        ("People Count Error", lambda r: agg(r, "people_error")),
        ("Hallucination Rate (%)", lambda r: 100 * agg(r, "people_hallucination")),
        ("Static Scene Correct (%)", lambda r: 100 * agg(r, "static_correct")),
        ("Degenerate Output (%)", lambda r: 100 * agg(r, "degenerate")),
    ]

    print(f"{'Metric':<30} {'3B-4bit':>10} {'8B-4bit':>10} {'Delta':>10} {'Winner':>8}")
    print("-" * 70)

    for name, fn in metrics:
        v3 = fn(r3b)
        v8 = fn(r8b)
        delta = v8 - v3
        # Determine winner (lower is better for latency, error, hallucination, degenerate)
        lower_better = any(
            k in name.lower()
            for k in ["latency", "error", "hallucination", "degenerate"]
        )
        if lower_better:
            winner = "3B" if v3 < v8 else "8B" if v8 < v3 else "TIE"
        else:
            winner = "8B" if v8 > v3 else "3B" if v3 > v8 else "TIE"

        delta_str = f"{delta:+.1f}"
        print(f"{name:<30} {v3:>10.1f} {v8:>10.1f} {delta_str:>10} {winner:>8}")

    # Per-frame comparison for interesting cases
    print(f"\n{'=' * 70}")
    print("  PER-FRAME HIGHLIGHTS")
    print(f"{'=' * 70}\n")

    for i in range(min(len(r3b), len(r8b))):
        f3, f8 = r3b[i], r8b[i]
        cam = f3["frame"]["camera"]
        r3_rich = f3["scores"].get("entity_richness", 0)
        r8_rich = f8["scores"].get("entity_richness", 0)
        if abs(r3_rich - r8_rich) >= 3 or f3["scores"].get(
            "people_hallucination"
        ) != f8["scores"].get("people_hallucination"):
            print(f"  [{cam}] {f3['frame']['filename']}")
            print(f"    3B: richness={r3_rich}, latency={f3['latency_ms']:.0f}ms")
            print(f"        {f3['vlm_text'][:100]}...")
            print(f"    8B: richness={r8_rich}, latency={f8['latency_ms']:.0f}ms")
            print(f"        {f8['vlm_text'][:100]}...")
            print()

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-tag", help="Tag for this run (e.g. '3B' or '8B')")
    parser.add_argument(
        "--compare", action="store_true", help="Compare 3B vs 8B results"
    )
    args = parser.parse_args()

    if args.compare:
        compare()
    elif args.model_tag:
        run_eval(args.model_tag)
    else:
        print("Usage: --model-tag 3B  or  --model-tag 8B  or  --compare")
