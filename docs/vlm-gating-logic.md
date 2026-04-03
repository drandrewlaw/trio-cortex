# VLM Gating Logic — When Does the Pipeline Call VLM?

## Overview

VLM (Vision Language Model) calls are expensive (~20-30s per call on RTX 3090). The pipeline uses a multi-layer gating system to minimize unnecessary calls while still capturing meaningful scene changes.

## Architecture

```
Every frame (~1/sec):
  YOLO (1ms, CPU)      → object counts (people, vehicles)
  V-JEPA (50ms, GPU)   → 768-dim scene vector (if available)
                            ↓
                    Gate: should we run VLM?
                            ↓ yes
  VLM (20-30s, GPU)    → scene description text
                            ↓
                    Dedup: is this a new observation?
                            ↓ yes
                    Store → PG (observations table)
```

## Gate 1: YOLO Count Change (with tolerance)

```python
_yolo_change_threshold = 3  # minimum change to trigger

people_delta = abs(current_people - last_people)
vehicle_delta = abs(current_vehicles - last_vehicles)
yolo_changed = people_delta >= 3 or vehicle_delta >= 3
```

- Ignores small fluctuations (±1-2 people at busy intersections)
- Catches real changes (new group arrives, vehicles enter/leave)
- Cost: 1ms per frame (CPU only)

## Gate 2: V-JEPA Scene Change

```python
_vjepa_change_threshold = 0.015   # cosine distance
_vjepa_anomaly_threshold = 0.05   # distance from baseline

# Compares current 768-dim vector to previous
change_score = 1.0 - cosine_sim(current_vec, last_vec)
vjepa_changed = change_score > 0.015

# Compares to historical baseline (EMA)
anomaly_score = 1.0 - cosine_sim(current_vec, baseline_vec)
vjepa_anomaly = anomaly_score > 0.05
```

- Detects visual changes YOLO misses (lighting, weather, crowd density)
- Requires 16 consecutive frames to fill buffer before first vector
- Cost: 50ms per frame (GPU)
- Note: V-JEPA may not load on all environments (graceful fallback)

## Gate 3: Adaptive Periodic Refresh

When neither YOLO nor V-JEPA triggers, the pipeline forces a VLM call on a schedule that adapts to scene stability:

```python
_force_vlm_min = 30    # initial: every 30 frames (~30s at 1fps)
_force_vlm_max = 300   # maximum: every 300 frames (~5 min)

# On each VLM skip:
unchanged_streak += 1

# When forced refresh fires:
if unchanged_streak >= force_vlm_every:
    run_vlm = True
    force_vlm_every = min(force_vlm_every * 2, 300)  # double interval

# When real change detected:
if yolo_changed or vjepa_changed:
    unchanged_streak = 0
    force_vlm_every = 30  # reset to short interval
```

**Behavior:**
- Active scene (people coming/going): VLM every ~30s
- Settling scene (counts stable): 30 → 60 → 120 → 240 → 300 frames between calls
- Static scene (empty parking lot at night): VLM once every ~5 minutes
- Sudden change: immediately resets to 30-frame interval

## Gate 4: Observation Deduplication

After VLM produces a description, the pipeline checks if it's essentially the same as the last one:

```python
# Compare first 100 chars of description + people count
desc_key = new_description[:100].lower()
last_key = last_description[:100].lower()

if desc_key == last_key and people_count == last_people_count:
    skip  # don't store duplicate observation
```

- Prevents the same scene from being stored 40 times per hour
- Catches VLM rephrasing the same scene slightly differently
- Only stores when something meaningfully changed

## VLM Trigger Summary

| Trigger | Condition | Response |
|---------|-----------|----------|
| YOLO count change | ±3 people or vehicles | Immediate VLM call |
| V-JEPA scene change | cosine distance > 0.015 | Immediate VLM call |
| V-JEPA anomaly | cosine distance from baseline > 0.05 | Immediate VLM call |
| Periodic refresh | N unchanged frames (adaptive 30-300) | Forced VLM call |
| No trigger | Counts stable, scene unchanged | VLM skipped |

## GPU Capacity Planning

Single RTX 3090 with Qwen2.5-VL-7B:
- VLM call: ~20-30s
- Max throughput: ~2-3 calls/min
- With adaptive gating: 5 cameras fit comfortably
- Without gating: 2 cameras max (every frame triggers VLM)

## Parameters

All tunable in `pipeline_unified.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `_yolo_change_threshold` | 3 | Min count delta to trigger VLM |
| `_force_vlm_min` | 30 | Initial refresh interval (frames) |
| `_force_vlm_max` | 300 | Max refresh interval (frames) |
| `_vjepa_change_threshold` | 0.015 | V-JEPA cosine distance for scene change |
| `_vjepa_anomaly_threshold` | 0.05 | V-JEPA cosine distance for anomaly |
