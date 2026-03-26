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
