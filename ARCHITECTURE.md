# Trio Enterprise — Unified Pipeline Architecture

## Overview

```
trio-core     = Shared Inference Server (VLM + YOLO, loaded once)
trio-cortex   = Cognitive Pipelines (capture + memory + assess, ~80MB each)
trio-console  = Frontend (dashboards, chat, analytics)
```

## System Architecture

```
┌─── trio-core (port 8000) ── Shared Inference Server ──────────────────┐
│                                                                        │
│   Models (loaded once, shared by all pipelines):                       │
│     VLM: Qwen3.5-VL-4B (3GB)    YOLO: v10n tiled (0.3GB)             │
│                                                                        │
│   POST /api/inference/detect        ← YOLO detection                  │
│   POST /api/inference/crop-describe ← VLM crop-then-describe          │
│                                                                        │
│   Console APIs (tenant-isolated):                                      │
│     /api/cameras  /api/events  /api/metrics  /api/alerts              │
│     /api/chat     /api/insights  /api/intelligence  /api/reports      │
└────────────────────────────────────────────────────────────────────────┘
         ▲ HTTP            ▲ HTTP            ▲ HTTP
         │                 │                 │
   ┌─────┴──────┐   ┌─────┴──────┐   ┌─────┴──────┐
   │ Pipeline 1 │   │ Pipeline 2 │   │ Pipeline N │   ← ~80MB each
   │ Home RTSP  │   │ EarthCam   │   │ Any source │
   │ 80MB       │   │ 75MB       │   │ 80MB       │
   └────────────┘   └────────────┘   └────────────┘
```

## Unified Pipeline — 6 Layers

Every camera goes through the same layers. Only Layer 1 (Capture) differs.

```
Layer 1: CAPTURE
  ┌──────────────┐  ┌──────────────────┐  ┌───────────────┐
  │ RTSP adapter │  │ EarthCam adapter │  │ File adapter  │
  │ ffmpeg 2fps  │  │ HLS poll / 120s  │  │ cv2.read()    │
  │ persistent   │  │ token auto-      │  │ loop for      │
  │ + MOG2 motion│  │ refresh          │  │ testing       │
  └──────┬───────┘  └────────┬─────────┘  └──────┬────────┘
         └──────────────────┬┘───────────────────┘
                            ▼
                     frame_bgr + jpeg

Layer 2: DETECT (via trio-core API, ~50ms)
  HTTP POST → /api/inference/detect
  YOLO v10n tiled 2×2 + NMS
  → people_count, vehicle_count, bounding boxes, crop regions

Layer 3: DESCRIBE (via trio-core API, ~39s)
  HTTP POST → /api/inference/crop-describe
  Phase 1: Crop-then-describe (×3 max crops)
    crop₁ → "black Tesla Model Y SUV"
    crop₂ → "person 30s, blue jacket"
    crop₃ → "silver BMW sedan"
  Phase 2: Full scene description + structured JSON entities

Layer 4: REMEMBER (local, in-pipeline)
  4-Layer Agent Memory (CoALA framework):
  ┌─ Working ────┐  Last 5 observations as VLM context
  ├─ Episodic ───┤  Timestamped events → episodic.json
  ├─ Semantic ───┤  Known entities + baseline → semantic.json
  └─ Procedural ─┘  Anomaly rules → procedural.json

  Memory Agent (Mem0-style): ADD / UPDATE / DELETE / NOOP per entity
  Pattern Detection: cross-episode analysis → daily routines

Layer 5: ASSESS (local, in-pipeline)
  Change Detection: current vs last observation
  Anomaly Assessment: current vs semantic baseline → severity level
    "Unknown vehicle at night" → HIGH
    "Regular BMW parked" → INFO

Layer 6: STORE (SQLite + disk)
  events table    → camera_id, description, severity, frame_path
  metrics table   → camera_id, people_count, timestamp
  frames/         → per-event JPEG + latest.jpg snapshot
  memory_store/   → per-camera JSON (semantic, episodic, procedural)
```

## Multi-Tenant Isolation

```
Every API endpoint filters by tenant:
  home/xyzz        → sees only cam_home_front
  foottraffic/1234 → sees only cam_timessquare
  security/abcd    → sees only cam_ce2ea47a

Isolation enforced at:
  cameras, events, metrics, alerts, chat, insights, intelligence
  Chat history stored server-side in SQLite (not localStorage)
```

## Resource Usage (Mac Mini M2 Pro 32GB)

```
Fixed cost:
  trio-core server:  VLM 3GB + YOLO 0.3GB + API = ~4GB
  System + OS:       ~4GB
  Total fixed:       ~8GB

Per pipeline:
  ~80MB (capture + memory + HTTP client)

Capacity:
  Memory limit:      24GB available → ~300 pipelines (theoretical)
  Actual limit:      VLM throughput (39s/event, serial)
                     → 5-10 active cameras practical
  Scaling option:    Multiple trio-core instances on different GPUs
```

## Autoresearch (Self-Tuning)

```
Per-camera optimization via Karpathy-style experiment loop:
  1. Capture 50 diverse frames
  2. Auto-label with Grounding DINO + SAM (free, local)
  3. Frozen eval: Entity Accuracy Score (0-100)
  4. Optuna Bayesian optimization over config dimensions
  5. Converge in ~8-12 experiments

Best config found (home camera):
  Qwen3.5-VL-4B + max_crops=3 → 78.9/100, 38.8s/frame
  Baseline was 74.9/100, 107s/frame (+5.3%, 2.7x faster)

Dimensions tuned: crop count, compression, padding, YOLO confidence, model size
```

## Repo Structure

```
machinefi/trio-core      Perception engine + API server
  src/trio_core/api/routers/inference.py   ← shared VLM+YOLO endpoints
  src/trio_core/api/demo_server.py         ← FastAPI app

machinefi/trio-cortex    Cognitive pipelines + memory
  pipeline_unified.py                      ← unified pipeline runner
  cortex/memory.py                         ← 4-layer agent memory
  cortex/memory_agent.py                   ← Mem0-style memory management
  cortex/stream.py                         ← RTSP stream processor + MOG2
  earthcam_proxy.py                        ← EarthCam HLS token refresh
  autoresearch/                            ← eval harness + experiment results
  memory_store/                            ← persistent memory (JSON)

machinefi/trio-console   Frontend dashboard
  src/app/analytics/home-intelligence.tsx  ← Home Intelligence view
  src/app/chat/page.tsx                    ← Ask Trio (server-side history)
  src/app/alerts/page.tsx                  ← Events + frame preview + rules
```

## Intelligence Synthesis Pipeline

Two pipelines in series — Perception produces data, Synthesis produces intelligence.

```
Camera → [Perception Pipeline] → raw events/memory → [Synthesis Pipeline] → insights/alerts
              real-time                                    async
           "what's in the frame"                      "what does it mean"
```

### Perception Pipeline (existing, real-time)

```
Stream → Hash(<1ms) → MOG2(1ms) → YOLO(50ms) → count changed? → VLM(10-30s) → Memory → Store
```

Output: raw events in SQLite + memory_store JSON

### Synthesis Pipeline (new, multi-timescale)

```
raw events + memory_store
       ↓
  ┌─ Real-time (per new event) ──────────────────────────────────┐
  │  Anomaly Scorer: is this event abnormal? (vs baseline)       │
  │  Dwell Tracker: entity entered/exited, duration calculation  │
  └──────────────────────────────────────────────────────────────┘
       ↓
  ┌─ Hourly ─────────────────────────────────────────────────────┐
  │  Baseline Engine: update μ/σ per camera/hour/day-of-week     │
  └──────────────────────────────────────────────────────────────┘
       ↓
  ┌─ Daily (2x/day) ────────────────────────────────────────────┐
  │  Pattern Miner: FP-Growth on discretized events             │
  │  → "delivery person at 3:30pm every weekday"                │
  └──────────────────────────────────────────────────────────────┘
       ↓
  ┌─ Daily/Weekly ──────────────────────────────────────────────┐
  │  LLM Synthesizer: multi-signal → natural language insight   │
  │  → daily digest, weekly report, proactive alerts            │
  └──────────────────────────────────────────────────────────────┘
       ↓
  Output: insights table, alerts, digests
```

Like OpenClaw's memory system — self-summarizes at daily/weekly/monthly cadence,
distilling raw observations into increasingly abstract intelligence.

### Wow Moment Test Cases

These scenarios validate that Synthesis is working. If the system can produce these
insights automatically, we've reached Palantir-level intelligence.

**Test 1: Suspicious Vehicle (Home/Security)**
```
"That Dark Gray SUV (seen 9x) appeared for the 4th time during quiet hours
(22:00-06:00) in the past 48 hours. Average dwell: 2.3 hours. This vehicle
was first seen 3 days ago and is NOT a regular. Recommend investigation."

Requires: Entity Re-ID + Temporal frequency + Baseline + Dwell time + LLM narrative
```

**Test 2: Foot Traffic Anomaly (Retail/Fund)**
```
"Foot traffic at Temple Bar is down 20% vs last Tuesday (85 vs 106 avg).
Weather data shows rain since 14:00. Historical pattern: rainy days show
-25% traffic (correlation 0.82). No action needed — weather-driven."

Requires: Baseline + Weather API fusion + Historical correlation + LLM reasoning
```

**Test 3: Recurring Pattern Discovery (Any)**
```
"Discovered: A delivery vehicle arrives every weekday at 15:30±15min
(confidence: 95%, 19/20 days). Average dwell: 12 minutes.
Suggestion: Pre-stage loading dock at 15:15."

Requires: Pattern mining + Dwell time + Temporal consistency + Actionable recommendation
```

**Test 4: Airport Cross-Correlation**
```
"Southwest flight WN1234 (737-800, from Dallas) landed at 14:32,
2 minutes ahead of schedule. Parking lot activity surge detected
14:35-14:50 (+40% vs baseline). This matches the typical post-landing
pattern for Midway arrivals."

Requires: VLM aircraft detection + FlightAware API + Temporal correlation + Baseline
```

**Test 5: Multi-Signal Security Alert**
```
"Contractor Badge #4472 (James Wilson) entered Server Room B2 for the
3rd time in 7 days during non-work hours. Each visit >45 minutes.
No matching maintenance work orders found. HIGH priority — recommend
immediate investigation."

Requires: Entity Re-ID + Temporal frequency + Baseline (work hours) + 
          External fusion (work order API) + Multi-signal anomaly scoring
```

### Synthesis Data Model

```sql
-- What's normal for each camera at each hour
baselines (camera_id, hour, dow, metric, mean, std, n_samples, last_updated)

-- Recurring patterns discovered by FP-Growth
patterns (id, camera_id, pattern_desc, entity_type, time_window, 
          support, confidence, last_seen, created_at)

-- Entity enter/exit + duration
dwell_events (entity_id, camera_id, entry_time, exit_time, dwell_seconds)

-- Multi-signal insights (the "wow" outputs)
insights (id, camera_id, type, confidence, signals_json, 
          narrative, actionable, created_at, dismissed)

-- LLM-generated daily/weekly summaries
digests (id, camera_id, period, summary, insights_json, created_at)
```

## Four-Layer Cognitive Model

```
Layer 1: PERCEPTION (感知)    — pixel-level change detection
  Stream → Hash → MOG2 → "something moved"
  Output: motion events, frames

Layer 2: EXTRACTION (提取)    — semantic understanding  
  YOLO → VLM → "it's a black Tesla Model Y, person in blue jacket"
  Output: entities, descriptions, counts

Layer 3: MEMORY (记忆)        — temporal association
  Semantic + Episodic → "I've seen this car 30 times, it's regular"
  Output: known entities, baselines, episode history

Layer 4: SYNTHESIS (综合)     — meaning & intelligence
  Baseline + Dwell + Pattern → "this van has been here 2h, unusual"
  Output: insights, alerts, digests, patterns
```

Each layer adds a dimension of understanding:
  Perception: pixel changes
  Extraction: what is it
  Memory:     have I seen it before
  Synthesis:  what does it mean

## World Model (JEPA-inspired, Lightweight)

Academic reference: LeCun's JEPA (predict in representation space), Fei-Fei Li's Spatial Intelligence.
Our approach: use existing VLM+YOLO structured output as "representations" — no new ML models.

```
Core idea: anomaly = expected state ≠ actual state

World State at time T:
  entities: [{id, appearance, position, routine_schedule}]
  expected: which entities SHOULD be here now (from learned routines)
  actual:   which entities ARE here now (from current observation)
  anomaly:  diff(expected, actual) with semantic explanation

Example:
  Expected (Tuesday 8:15am): MY_CAR at driveway, NEIGHBOR_CAR at curb
  Actual:                     MY_CAR missing, unknown SUV at driveway
  Anomaly:                    "MY_CAR didn't leave on schedule. Unknown SUV in its spot."
```

### Implementation Stack (no new models)

```
Entity Tracker (existing)
  └── visit_timestamps per entity
       ↓
Routine Extractor (new)
  └── analyze timestamps → "Mon-Fri 08:00±15min"
       ↓
Scene State Predictor (new)  
  └── given (camera, current_time, day_of_week)
      → predict expected entities + positions
       ↓
State Comparator (new)
  └── diff(expected, actual) → anomalies with explanation
       ↓
LLM Narrator (existing Gemini/local)
  └── "MY_CAR should have left by 8:30 but is still here.
       This hasn't happened in the last 20 weekdays."
```
