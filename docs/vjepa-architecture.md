# V-JEPA Architecture — Stateless GPU Service Design

## Finding

V-JEPA encoding is a **stateless pure function**: 16 frames in → 768-dim vector out. No internal state on the GPU side. All stateful logic (frame buffer, history, EMA, anomaly scoring) runs in CPU-only pipeline code.

This means V-JEPA encoding can be extracted into a **shared GPU service** — one model instance serving all pipelines, instead of each pipeline loading its own copy.

## Current Architecture (per-pipeline model)

```
Pipeline 1: [V-JEPA encoder 400MB VRAM] → encode → vector
Pipeline 2: [V-JEPA encoder 400MB VRAM] → encode → vector
Pipeline 3: [V-JEPA encoder 400MB VRAM] → encode → vector
Pipeline 4: [V-JEPA encoder 400MB VRAM] → encode → vector
Pipeline 5: [V-JEPA encoder 400MB VRAM] → encode → vector

Total V-JEPA VRAM: ~2 GB (5 × 400MB)
Each encoder is 99% idle (50ms encode per ~5s = 1% utilization)
```

## Target Architecture (shared stateless service)

```
Pipeline 1: [frame buffer, history, EMA] → POST /encode → ┐
Pipeline 2: [frame buffer, history, EMA] → POST /encode → ├→ V-JEPA Service [1 encoder, 400MB VRAM]
Pipeline 3: [frame buffer, history, EMA] → POST /encode → ┤   port 11566
Pipeline 4: [frame buffer, history, EMA] → POST /encode → ┤   stateless: frames in → vector out
Pipeline 5: [frame buffer, history, EMA] → POST /encode → ┘

Total V-JEPA VRAM: 400 MB (shared)
Scales to unlimited pipelines with no additional VRAM
```

## Why Separate Service (not in trio-core)

- trio-core is open-sourced — V-JEPA integration is proprietary for now
- Separate process = independent deployment, restart, scaling
- Can run on different GPU if needed (e.g., V-JEPA on CPU server, VLM on GPU server)
- Clean separation of concerns: trio-core = VLM+YOLO, vjepa-service = scene encoding

## Stateless vs Stateful Split

| Component | Where | GPU? | Stateful? |
|-----------|-------|------|-----------|
| V-JEPA encoder forward pass | Service (port 11566) | Yes | No — pure function |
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

## Adaptive VLM Prompting (V-JEPA as pipeline brain)

V-JEPA change magnitude determines VLM prompt strategy:

| V-JEPA Signal | Change Score | VLM Prompt | Expected VLM Time |
|---------------|-------------|------------|-------------------|
| Anomaly | baseline distance > 0.05 | "URGENT: describe what is unusual" | 20-30s (full) |
| Significant change | 0.03 - 0.08 | "Describe what is new or different" | 15-20s |
| Subtle change | 0.015 - 0.03 | "Briefly note what shifted. One sentence." | 5-10s |
| Periodic refresh | no change detected | "Any change? Reply 'No change' if same." | 3-5s |

**V-JEPA decides:**
1. WHETHER to call VLM (gate — skip if no change)
2. WHAT to ask VLM (prompt adapts to change magnitude)
3. HOW URGENT it is (anomaly gets full analysis)

## Resource Impact

| Metric | Before (per-pipeline) | After (shared service) |
|--------|----------------------|----------------------|
| V-JEPA VRAM | 5 × 400MB = 2 GB | 1 × 400MB |
| Encoding speed | 50ms (GPU) | 50ms (same GPU) |
| Max cameras (V-JEPA) | ~8 (VRAM limited) | Unlimited |
| Pipeline startup | ~30s (model loading) | Instant (HTTP client) |
| Pipeline RAM | ~1 GB (model in RAM) | ~100 MB (buffer + history only) |

## Implementation Priority

1. **Now:** Frame skip (every 5th frame) + adaptive VLM prompting — no architecture change needed
2. **Next:** Extract V-JEPA to separate service on port 11566
3. **Future:** Temporal pattern recognition from vector sequences (#26 item 4)
