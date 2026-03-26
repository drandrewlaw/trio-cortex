# Exp2: Autoresearch Baseline — Frozen Eval

**Date:** 2026-03-25
**Camera:** Reolink Front Door (192.168.86.45)
**Goal:** Establish baseline Entity Accuracy Score on frozen eval set

## Setup

- **Eval set:** 50 frames, human-labeled ground truth
- **Categories:** daytime+people, daytime+vehicles, dusk, night, dawn
- **Pipeline:** YOLO v10n (tiled, conf=0.25) + Qwen3-VL-4B (crop-then-describe)
- **Metric:** Entity Accuracy Score (0-100)
  - 40% people accuracy + 30% vehicle accuracy + 20% detail accuracy + 10% speed

## Current Config (baseline)

```
MOG2: varThreshold=16, history=1000, learningRate=0.002
YOLO: tiled=True, confidence=0.25, correction_factor=1.6
VLM:  Qwen3-VL-4B-Instruct-4bit, 50% token compression, 5 max crops, 15% padding
Stream: fps=2, min_contour_area=800, motion_frames=2, cooldown=30s
Memory: regular_threshold=3, quiet_hours=[22,6]
```

## Results

| Metric | Score |
|--------|-------|
| **Total Score** | **74.9** |
| People Accuracy | 99.2% ✅ |
| Vehicle Accuracy | 80.0% ⚠️ |
| Detail Accuracy | 50.9% ❌ |
| Speed Score | 10.8% ❌ |
| Avg seconds/frame | 107.0s |
| Frames evaluated | 50 |

### Per-Category Breakdown

| Category | N | People | Vehicles | Details | Avg Time |
|----------|---|--------|----------|---------|----------|
| daytime_people | 7 | 94.3 | 59.3 | 42.1 | 88.5s |
| daytime_vehicles | 6 | 100.0 | 80.0 | 46.7 | 93.1s |
| daytime_special | 2 | 100.0 | 72.5 | 44.4 | 136.9s |
| daytime_empty | 3 | 100.0 | 66.7 | 40.0 | 97.1s |
| morning_vehicles | 7 | 100.0 | 78.6 | 54.6 | 136.1s |
| late_afternoon | 4 | 100.0 | 96.2 | 58.4 | 114.2s |
| dusk_vehicles | 5 | 100.0 | 97.0 | 61.7 | 117.7s |
| dusk_people | 1 | 100.0 | 80.0 | 51.7 | 149.0s |
| twilight | 1 | 100.0 | 70.0 | 55.0 | 147.0s |
| night_ir | 4 | 100.0 | 81.2 | 54.6 | 138.3s |
| night_dark | 4 | 100.0 | 85.0 | 50.0 | 49.4s |
| late_night_empty | 4 | 100.0 | 85.0 | 50.0 | 59.6s |
| dawn_ir | 1 | 100.0 | 85.0 | 50.0 | 117.9s |
| dawn_color | 1 | 100.0 | 100.0 | 61.7 | 207.9s |

### Worst Frames

| Frame | Category | People | Vehicles | Details | Issue |
|-------|----------|--------|----------|---------|-------|
| frame_001 | daytime_people | 60 | 60 | 38 | Missed 1 of 2 people, poor vehicle detail |
| frame_004 | daytime_people | 100 | 45 | 30 | Detected 2v but GT has 3v, worst detail score |
| frame_002 | daytime_people | 100 | 60 | 38 | Vehicle type mismatch |
| frame_008 | daytime_people | 100 | 60 | 38 | Vehicle detail wrong |
| frame_009 | daytime_empty | 100 | 60 | 38 | Vehicle detail wrong |

### Key Findings

1. **People detection is excellent** (99.2%) — YOLO catches nearly everyone
2. **Vehicle counting is decent** (80%) — occasional over/under count
3. **Detail accuracy is the biggest gap** (50.9%) — VLM misidentifies brands frequently ("Mercedes" when it's not)
4. **Speed is terrible** (107s/frame) — crop-then-describe adds ~60s of VLM overhead
5. **Night/dark frames are fastest** (49-60s) — fewer crops to process
6. **Dawn frames are slowest** (207s) — high contrast triggers many crops
7. **Daytime people frames score worst overall** — both people and vehicle accuracy drop

## Next Steps (Autoresearch Priority)

1. **Dimension 4: Speed** — 107s → target <45s
   - Reduce max crops from 5 to 2-3
   - Skip vehicle crops when count unchanged from last frame
   - Increase compression ratio from 50% to 65%

2. **Dimension 3: VLM Detail Quality** — 50.9% → target >70%
   - Improve prompt to reduce hallucinated brands
   - Add "if unsure say unknown" instruction
   - Test larger crop padding for better context

3. **Dimension 2: Vehicle Accuracy** — 80% → target >90%
   - Investigate over-counting (YOLO detecting same car twice in tiled mode)
   - Adjust NMS threshold for tiled detection
