# Trio Cortex — Cognitive Intelligence Layer

Continuous video stream processing with agent memory, anomaly detection, and scene intelligence.

## Architecture

```
RTSP Camera → ffmpeg (persistent connection, 2fps)
  → MOG2 background subtraction (1ms/frame, learns sun/shadows)
  → Foreground detected? → YOLO confirmation (50ms)
  → Object count changed? → Crop-then-describe (VLM per object, 10s each)
  → Full scene description (VLM, 35s)
  → 4-Layer Agent Memory (working/episodic/semantic/procedural)
  → Anomaly Detection (current vs learned baseline)
  → Pattern Recognition (routines, trends)
  → Event Storage (SQLite + JSON)
```

## Components

| Module | Purpose |
|--------|---------|
| `cortex/stream.py` | Persistent RTSP stream processor with MOG2 background subtraction, YOLO trigger, 30s heartbeat auto-reconnect |
| `cortex/describer.py` | VLM scene description with crop-then-describe — identifies vehicle make/model (Tesla Model Y, BMW sedan), person details (age, clothing, items) |
| `cortex/detector.py` | YOLO v10n wrapper with `detect_with_crops()` — returns bounding boxes + cropped images for fine-grained VLM analysis |
| `cortex/memory.py` | 4-layer persistent memory (CoALA framework): working, episodic, semantic, procedural |
| `cortex/memory_agent.py` | Mem0-style memory management — ADD/UPDATE/DELETE/NOOP decisions per observation, cross-episode pattern detection |
| `cortex/scene_tracker.py` | Entity-level change detection (people/vehicle count diff) |
| `cortex/adaptive_motion.py` | Self-calibrating motion threshold via VLM feedback |
| `cortex/graph.py` | In-memory knowledge graph with structured queries (affluence, security, traffic, demographics) |
| `cortex/extractor.py` | Regex-based entity extraction from VLM descriptions |
| `cortex/local_extractor.py` | Local LLM entity extraction (Qwen3.5 via rapid-mlx) |

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Run continuous pipeline (watches camera for N hours)
python pipeline_stream.py --hours 4

# Run KG API server (port 8001)
python api.py
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `TRIO_CAMERA_IP` | `192.168.86.45` | Camera IP address |
| `TRIO_CAMERA_NAME` | `Home — Front Door` | Camera display name |
| `TRIO_CAMERA_ID` | `cam_home_front` | Camera identifier |
| `TRIO_CAMERA_URL` | (auto) | Full RTSP URL (overrides IP) |

## Dependencies

- **trio-core**: Used as inference engine — YOLO detection (`trio_core.counter.PeopleCounter`) and VLM description (`trio_core.engine.TrioCore`)
- **OpenCV**: MOG2 background subtraction, image processing
- **ffmpeg**: RTSP stream decoding (must be installed separately)
- **aiosqlite**: Async SQLite for event/metric storage

## Data

- `memory_store/` — Persistent agent memory (episodic.json, semantic.json, procedural.json, hourly_patterns.json)
- `results/` — Live entity extraction output
- `exp/` — Experiment logs

## Key Design Decisions

1. **Persistent ffmpeg pipe** over per-frame capture — 3.3fps vs 0.5fps, catches 95%+ of pedestrians
2. **MOG2 background subtraction** over pixel diff — immune to sun/shadow/leaves, zero false triggers
3. **Crop-then-describe** — YOLO crops each object, VLM describes individually at close range for brand/model identification
4. **30s event cooldown + 3/5 stability window** — prevents YOLO count flicker from spamming events
5. **select.select heartbeat** — detects stalled ffmpeg within 30s, auto-reconnects without external restart
6. **Semantic memory learns "normal"** — vehicles seen 3+ times become "regular", anomalies only fire for truly unknown entities
