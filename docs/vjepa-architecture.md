# V-JEPA Architecture — Shared Stateless GPU Service

## Finding

V-JEPA encoding is a **stateless pure function**: 16 frames in → 768-dim vector out. No internal state on the GPU side. All stateful logic (frame buffer, history, EMA, anomaly scoring) runs in CPU-only pipeline code.

This means V-JEPA encoding can be extracted into a **shared GPU service** — one model instance serving all pipelines, instead of each pipeline loading its own copy.

## Current Architecture (per-pipeline model, problematic)

```
Pipeline 1: [V-JEPA encoder 400MB VRAM] → encode → vector
Pipeline 2: [V-JEPA encoder 400MB VRAM] → encode → vector
Pipeline 3: [V-JEPA encoder 400MB VRAM] → encode → vector
Pipeline 4: [V-JEPA encoder 400MB VRAM] → encode → vector
Pipeline 5: [V-JEPA encoder 400MB VRAM] → encode → vector

Total V-JEPA VRAM: ~2 GB (5 × 400MB)
Each encoder is 99% idle (50ms encode per ~5s = 1% utilization)
Doesn't scale: 10 cameras = 4 GB, 20 cameras = OOM
```

## Target Architecture (shared stateless GPU service)

```
Pipeline 1: [frame buffer, history, EMA] → POST /encode → ┐
Pipeline 2: [frame buffer, history, EMA] → POST /encode → ├→ V-JEPA Service [1 encoder, 400MB VRAM]
Pipeline 3: [frame buffer, history, EMA] → POST /encode → ┤   port 11566, GPU
Pipeline 4: [frame buffer, history, EMA] → POST /encode → ┤   stateless: frames in → vector out
Pipeline 5: [frame buffer, history, EMA] → POST /encode → ┘

Total V-JEPA VRAM: 400 MB (constant, regardless of camera count)
Encoding speed: 50ms per call (GPU)
Every frame encoded (no frame skip — full temporal resolution)
```

## Why Separate Service (not in trio-core)

- trio-core is open-sourced — V-JEPA integration is proprietary for now
- Separate process = independent deployment, restart, scaling
- Can run on different GPU if needed
- Clean separation: trio-core = VLM+YOLO, vjepa-service = scene encoding
- Lives in trio-cortex repo (private) at `services/vjepa/`

## Stateless vs Stateful Split

| Component | Where | GPU? | Stateful? |
|-----------|-------|------|-----------|
| V-JEPA encoder forward pass | Service (port 11566) | Yes | **No — pure function** |
| 16-frame buffer accumulation | Pipeline subprocess | No | Yes — per camera |
| Cosine distance comparison | Pipeline subprocess | No | Yes — needs previous vector |
| EMA temporal prediction | Pipeline subprocess | No | Yes — running average |
| Anomaly baseline scoring | Pipeline subprocess | No | Yes — 50-vector history |
| Change threshold logic | Pipeline subprocess | No | Yes — streak counter |

## Service API

```
POST /api/vjepa/encode
  Body: {
    "frames_b64": ["base64_jpeg_1", ..., "base64_jpeg_16"],
    "resolution": 384  // or 512 for high-res cameras
  }
  Response: {
    "vector": [768 floats],
    "latency_ms": 50
  }

GET /health
  Response: {"status": "ok", "model": "vjepa2_1_vit_base_384", "device": "cuda"}
```

## V-JEPA as Pipeline Brain — Adaptive VLM Prompting

V-JEPA doesn't just gate VLM calls — it determines **what to ask VLM** based on change magnitude:

| V-JEPA Signal | Change Score | VLM Prompt Strategy | Expected VLM Time |
|---------------|-------------|---------------------|-------------------|
| Anomaly | baseline distance > 0.05 | Full urgent: "describe what is UNUSUAL" | 20-30s |
| Significant change | 0.03 - 0.08 | Focused: "describe what is NEW or DIFFERENT" | 15-20s |
| Subtle change | 0.015 - 0.03 | Minimal: "briefly note what shifted. One sentence." | 5-10s |
| Periodic refresh | no change | Status check: "reply 'No change' if same" | 3-5s |

**V-JEPA decides:**
1. **WHETHER** to call VLM (gate — skip if no change)
2. **WHAT** to ask VLM (prompt adapts to change magnitude)
3. **HOW URGENT** it is (anomaly gets full analysis, stable gets 1 sentence)

**Why this matters:**
- Stable scenes get 3-5s VLM responses instead of 20-30s → GPU freed faster
- "No significant change" responses trigger dedup → no DB write → less duplicate counting
- Anomalies get detailed analysis → important events aren't missed
- Same GPU handles more cameras because 60%+ of VLM calls complete 3-4x faster

## Resource Impact

| Metric | Before (per-pipeline) | After (shared service) |
|--------|----------------------|----------------------|
| V-JEPA VRAM | N × 400MB (grows with cameras) | **400 MB constant** |
| Encoding speed | 50ms (GPU) | **50ms (same GPU)** |
| Max cameras (V-JEPA) | ~8 (VRAM limited) | **Unlimited** |
| Pipeline startup | ~30s (model loading) | **Instant** (HTTP client) |
| Pipeline RAM | ~1 GB (model in RAM) | **~100 MB** (buffer + history) |
| Frame rate | Every frame | **Every frame** (no skip) |
| VLM response (stable) | 20-30s (full prompt) | **3-5s** (adaptive) |
| Duplicate observations | Many | **Near zero** |

## Deployment

Managed by `deploy/start.sh` — three processes:

```bash
# Port 11565: trio-core (VLM + YOLO) — open source
# Port 11566: vjepa service (scene encoding) — proprietary, in cortex repo
# Port 8000:  cortex API (pipeline manager + system metrics)
```

Environment: `VJEPA_URL=http://localhost:11566`

## Implementation

| File | Action |
|------|--------|
| `services/vjepa/server.py` | New — FastAPI, loads V-JEPA model, exposes /api/vjepa/encode |
| `pipeline_unified.py` | Remove local model loading, call vjepa service via HTTP, adaptive VLM prompt |
| `deploy/start.sh` | Add vjepa service lifecycle (port 11566) |
| `.env.example` | Add VJEPA_URL |

## Future (from issue #26)

1. ✅ **Adaptive VLM prompting** — implementing now
2. **Temporal pattern recognition** — V-JEPA vector sequences → detect recurring patterns
3. **Vector-based scene classification** — MLP on vectors → predict labels without VLM
4. **Cross-camera correlation** — compare vectors across cameras → deduplicate events
5. **Vector-to-text projection** — bridge V-JEPA to LLM embedding space (research)
