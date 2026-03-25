# Exp1: Live Camera Pipeline v3 — First Real-World Test

**Date:** 2026-03-24
**Camera:** Reolink Front Door (192.168.86.45)
**Duration:** 4 hours (started 11:05, target 15:05)
**Goal:** Validate full L1+L2+L3 pipeline with agent memory on real RTSP camera

## Setup

- **VLM:** Qwen3-VL-4B-Instruct-4bit (local MLX, ~33s/frame)
- **YOLO:** v10n (tiled=True, confidence=0.25, correction=1.6)
- **Memory:** Fresh start (cleared all previous memory)
- **Adaptive Motion:** calibration_cycles=8, recalibrate_every=30, initial_threshold=0.01
- **Interval:** 60s between cycles
- **Cost:** $0 (fully local)
- **Machine:** Apple M2 Pro 32GB

## What we're testing

1. Does VLM produce useful descriptions of a real residential scene?
2. Does YOLO accurately count people/vehicles in real conditions?
3. Does semantic memory correctly learn "what's normal"?
4. Does adaptive motion threshold self-calibrate?
5. Does the system detect meaningful events (person, vehicle arrive/depart)?
6. Can cross-episode pattern detection find routines?

## Results (updating as experiment runs)

### Calibration Phase (cycles 1-8, ~8 minutes)

- Adaptive threshold: 0.01 → **0.10** (learned from 8 samples)
- Problem: threshold too close to baseline noise (0.09-0.11)
- GPU: 100% — every frame triggers VLM because diff barely exceeds threshold
- **Calibration fix needed:** percentile-based instead of midpoint

### First 30 minutes (27 cycles)

| Metric | Value |
|--------|-------|
| VLM calls | 27 (0 skips — threshold too low) |
| VLM skips | 0 |
| GPU usage | ~100% (no rest) |
| Observations | 24 |
| Known vehicles | 9 (3 regular) |
| Known persons | 0 (quiet residential morning) |
| Episodes | 16 |
| High severity | 0 |
| Patterns detected | 1 ("vehicle_arrived at 18:00, 5 occurrences") |

### Key Events Captured

1. **[HIGH] Person walking dog** — "A person wearing a gray hoodie and black pants is walking a small dog on a leash along the sidewalk" (YOLO: 1 person)
2. **[INFO] Person left** — "1 person(s) left" (auto-detected departure)
3. **[MEDIUM] Unknown vehicles** — silver sedan, gray Mercedes, dark purple Volvo SUV, blue car
4. **silver unknown car → REGULAR** after 8 sightings (semantic memory learned!)

### Vehicles Learned

```
silver unknown car: 8x → REGULAR ✓
gray unknown car: 5x → REGULAR ✓
blue unknown car: 6x → REGULAR ✓
silver BMW car: 1x → tracking
dark purple Volvo SUV: 1x → tracking
gray BMW car: 2x → tracking
```

### Issues Found

1. **GPU 100%** — adaptive threshold calibrated to 0.10 but baseline noise is 0.09-0.11, so every frame triggers VLM
   - Fix: use 95th percentile of unchanged diffs as noise ceiling (implemented, needs re-test)
2. **Reolink motion API not working** — returns empty response, falls back to always-True
   - Root cause: password special characters not properly encoded for HTTP API
3. **"Scene changed significantly" spam** — word overlap check (70%) triggers on minor VLM wording changes
4. **VLM inconsistent vehicle naming** — "silver unknown car" vs "silver unknown sedan" vs "silver BMW sedan" = 3 different entities for same car
   - Need fuzzy matching in semantic memory
5. **Proxy needs long lifetime** — original 2hr sleep expired, pipeline lost camera
   - Fixed: set to 8 hours

### Working Well

1. **VLM descriptions are detailed and accurate** for real outdoor scenes
2. **YOLO correctly detects people and vehicles** in residential setting
3. **Memory Agent ADD/UPDATE/NOOP decisions** are correct
4. **Episodic memory** properly records arrivals and departures
5. **Working memory** — VLM says "scene remains unchanged from previous" (context works!)
6. **Pattern detection** found "recurring vehicle_arrived at 18:00"
7. **Pipeline stability** — no crashes in 30+ minutes of continuous operation
8. **Zero cost** — entire pipeline runs locally

### Motion Detection Evolution (iterations during exp1)

**Iteration 1: Pixel diff (threshold=0.003)**
- Result: 100% trigger rate, GPU 100%
- Problem: sunlight/shadow/leaves cause constant pixel changes

**Iteration 2: Adaptive threshold via VLM feedback**
- Calibration: VLM judges each frame, system learns optimal threshold
- Result: calibrated to 0.10, but baseline noise is 0.09-0.11
- Problem: threshold too close to noise floor, still 100% trigger

**Iteration 3: Raised initial threshold to 0.15**
- Result: still mostly triggering (noise drifts above 0.15 in direct sun)
- Problem: pixel diff fundamentally wrong for outdoor cameras

**Iteration 4: Removed VLM description overlap check**
- Previously: VLM saying different words for same scene → "changed" → threshold stays low
- Fix: only entity-level changes (people/vehicle count) count as "changed"
- Result: calibration now sees mostly "unchanged", but threshold still too low

**Iteration 5: YOLO-based motion gate (SOTA approach)**
- Replaced pixel diff entirely with YOLO object-level comparison
- Logic: if YOLO sees same objects as last frame → skip VLM (50ms vs 33s)
- Result: **50% skip rate achieved** — GPU rests half the time
- This is the correct approach for outdoor cameras

### Current Status (end of exp1)

| Metric | Value |
|--------|-------|
| Skip rate | **50%** (YOLO gate) |
| GPU duty cycle | ~50% (down from 100%) |
| Semantic memory | accumulating (vehicles learned) |
| Episodes | accumulating |
| Pipeline stability | stable (no crashes) |

## Next Steps

- [ ] Debug cycles with no YOLO output (capture latency?)
- [ ] Add fuzzy vehicle matching ("silver car" ≈ "silver sedan")
- [ ] Fix Reolink HTTP API authentication (proper password encoding)
- [ ] Run full 4-hour test with YOLO gate
- [ ] Measure actual GPU usage with monitoring tool
- [ ] Compare quality of events: v1 (all noise) vs v3 (meaningful only)

### Iteration 7: Continuous Stream (v4 architecture)
- Problem: 30s polling misses 83% of pedestrians (5s transit / 30s interval)
- SOTA: continuous RTSP stream + MOG2 background subtraction
- Implementation: ffmpeg grabs every 2s (can't use cv2.VideoCapture through Tailscale proxy)
- MOG2 learns background (sun, shadows, trees) and only triggers on foreground objects
- Result:
  - 360 frames processed, **0 false motion triggers** (vs 100% false triggers before)
  - **GPU completely idle** when nothing happening (vs 100% before)
  - When activity occurs: MOG2 (1ms) → YOLO (50ms) → VLM (33s) only on real events
- Tradeoff: 2s frame interval (ffmpeg overhead) vs true continuous stream (~0.2s with cv2)
  The Tailscale proxy doesn't support persistent RTSP connections for OpenCV

### Iteration 6: YOLO stability window
- Problem: YOLO detects 1 or 2 vehicles for the same scene (detection noise)
- Fix: require 3 consecutive frames with same count before changing baseline
- Result: 25% skip rate, occasional false triggers from 1↔2 vehicle flicker
- Next: could add Kalman smoothing to YOLO counts (trio-core already has this)
