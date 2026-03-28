# Trio Cortex — Cognitive Video Intelligence

Turns any IP camera into a cognitive sensor. Combines V-JEPA 2 scene understanding with VLM 8B semantic extraction to produce actionable intelligence from continuous video streams.

## Architecture

```
Camera Stream (2fps)
  │
  ├─ YOLO (100ms) ─── object detection, people/vehicle counts
  ├─ V-JEPA 2 (1.2s) ─ 768-dim scene vector from 16-frame temporal encoding
  │                     change detection + anomaly scoring
  │
  └─ VLM triggered? (count changed OR scene shifted OR anomaly detected)
       │
       ├─ YES → VLM 8B (17s) → scene understanding, entity descriptions
       │         → Entity Tracking → Memory → Synthesis → World Model
       │         → Store event + insights
       │
       └─ NO  → skip VLM, store only counts + V-JEPA vector
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start the inference server (trio-core, loads VLM + YOLO once)
TRIO_MODEL="mlx-community/Qwen3-VL-8B-Instruct-4bit" python -m api.server

# 3. Run a pipeline
# EarthCam (HLS stream)
python pipeline_unified.py --source earthcam --earthcam-id timessquare \
  --camera-id cam_timessquare --camera-name "Times Square" --hours 24

# RTSP camera
python pipeline_unified.py --source rtsp \
  --rtsp-url "rtsp://user:pass@192.168.1.100/stream" \
  --camera-id cam_front --camera-name "Front Door" --hours 24

# Video file (for testing/benchmarking)
python pipeline_unified.py --source file --file video.mp4 \
  --camera-id cam_test --camera-name "Test" --hours 1
```

## Pipeline Layers

| Layer | Component | Latency | Purpose |
|-------|-----------|---------|---------|
| **Perception** | YOLO v10n | 100ms | Object detection, counting |
| **Perception** | V-JEPA 2 ViT-B | 1.2s | Scene change detection, temporal encoding |
| **Extraction** | Qwen3-VL-8B | 17s | Scene understanding, entity descriptions |
| **Memory** | Entity Tracker | <1ms | Identity matching, regular detection |
| **Memory** | Semantic Memory | <1ms | Scene history, activity patterns |
| **Synthesis** | Baseline Engine | <1ms | Welford's online mean/std, z-score anomaly |
| **Synthesis** | World Model | <1ms | Entity type + behavior anomaly detection |
| **Store** | SQLite + JSON | 7ms | Events, metrics, frames |

## Key Components

| File | Purpose |
|------|---------|
| `pipeline_unified.py` | Main pipeline orchestrator — same code for any camera |
| `cortex/world_model.py` | JEPA-inspired scene prediction + anomaly detection |
| `cortex/synthesis.py` | Baseline engine, dwell tracking, pattern mining, insight generation |
| `cortex/entity_tracker.py` | Entity identity via appearance normalization + spatial matching |
| `cortex/memory.py` | Semantic/episodic/procedural memory with scene history |
| `cortex/memory_agent.py` | Autonomous ADD/UPDATE/DELETE memory management |
| `cortex/metrics.py` | Per-stage latency histograms, quality gauges |
| `cortex/stream.py` | Persistent ffmpeg stream with MOG2, auto-reconnect |
| `earthcam_proxy.py` | EarthCam HLS token management |
| `api/` | FastAPI server — events, intelligence, metrics APIs |

## V-JEPA 2 Integration

V-JEPA 2.1 ViT-B (87M params) runs on Apple Silicon MPS as a scene change detector:

- Encodes 16-frame video clips into 768-dim scene vectors
- EMA temporal prediction: detects when scene dynamics deviate from expected
- Dual scoring: `change_score` (frame-to-frame) + `anomaly_score` (vs baseline)
- Gates VLM calls — saves ~80% of VLM compute on static scenes
- High-res cameras (e.g. RTSP 2880x1616) use 512x512 input for more detail

## Intelligence Output

The pipeline produces structured insights surfaced via API:

- **`/api/intelligence/scene-summary`** — What Trio Knows per camera
- **`/api/intelligence/feed`** — Recent anomaly insights
- **`/api/intelligence/known-entities`** — Tracked regulars
- **`/api/intelligence/brief`** — Per-camera intelligence brief

Example insight:
> "People count is unusually low — only 3 vs the typical 15 at this hour.
> This is a significant deviation for Wednesday around 14:00 (based on 120 observations)."

## EarthCam Feeds

Available cameras in `earthcam_proxy.py`:

| ID | Location |
|----|----------|
| `timessquare` | Times Square, NYC |
| `dublin_templebar` | Temple Bar, Dublin |
| `marcoisland_bikeshop` | Marco Island, FL |
| `midway_airport` | Chicago Midway |
| `taipei_linkou` | Linkou District, Taipei |

## Requirements

- Python 3.12+
- Apple Silicon Mac (M1/M2/M3/M4) for V-JEPA 2 MPS + VLM MLX
- ffmpeg (for video stream decoding)
- trio-core (inference server — YOLO + VLM)
- PyTorch 2.x with MPS support
- ~8GB RAM per pipeline (V-JEPA + PyTorch overhead)
