# Trio Cortex — Self-Tuning Camera Intelligence (SOTA Design)

## Vision

Every camera automatically converges to optimal detection config within 24 hours of deployment. Zero human tuning. Zero cloud labeling cost.

## Architecture

```
┌─ OBSERVE (Hour 0-4) ──────────────────────────────────────┐
│ Conservative defaults → collect frames at diverse times    │
│ Frame selector: cover day/night/people/vehicles/empty      │
│ Output: 200+ candidate frames                             │
└────────────────────────┬───────────────────────────────────┘
                         ▼
┌─ AUTO-LABEL (Hour 4-5, $0) ────────────────────────────────┐
│ Grounding DINO: text prompts → bounding boxes              │
│   "person" "car" "truck" "dog" "bicycle" → zero-shot det   │
│ SAM: bbox → precise segmentation masks                     │
│ Florence-2: crop → caption ("silver Toyota sedan")         │
│                                                             │
│ Confidence filter: keep labels >0.7 confidence              │
│ Diversity filter: select 50 representative frames           │
│ Output: ground_truth.json (frozen eval set)                 │
└────────────────────────┬───────────────────────────────────┘
                         ▼
┌─ BASELINE (Hour 5-6) ──────────────────────────────────────┐
│ Run frozen eval (run_eval.py) with default config           │
│ Establish baseline Entity Accuracy Score                    │
│ Output: baseline.json (score, per-frame breakdown)          │
└────────────────────────┬───────────────────────────────────┘
                         ▼
┌─ EVOLVE (Hour 6-14, Optuna) ──────────────────────────────┐
│ Bayesian hyperparameter optimization per dimension:         │
│                                                             │
│ Dim 1: Detection sensitivity                               │
│   optuna.suggest: min_contour_area [300-5000]               │
│                   motion_frames_required [1-5]              │
│                   varThreshold [8-30]                       │
│                                                             │
│ Dim 2: YOLO accuracy                                       │
│   optuna.suggest: confidence [0.10-0.50]                    │
│                   tiled [True/False]                        │
│                   nms_threshold [0.3-0.7]                   │
│                                                             │
│ Dim 3: VLM quality                                         │
│   optuna.suggest: max_crops [0-5]                           │
│                   pad_ratio [0.05-0.40]                     │
│                   compress_ratio [0.3-0.7]                  │
│                                                             │
│ Each trial: apply config → run_eval → score                 │
│ Optuna TPE sampler + MedianPruner (stop bad trials early)   │
│ Budget: 20 trials per dimension, ~45min each                │
│ Convergence: stop if <0.5 improvement for 5 consecutive     │
│                                                             │
│ Output: best_config.json per dimension                      │
└────────────────────────┬───────────────────────────────────┘
                         ▼
┌─ DEPLOY (Hour 14) ────────────────────────────────────────┐
│ Merge best configs across all dimensions                    │
│ Run final eval to confirm combined score                    │
│ Save to camera metadata_json in SQLite                      │
│ Restart pipeline with optimal config                        │
│ Notify: "Camera optimized: 74.9 → 86.2 (+15%)"            │
└────────────────────────┬───────────────────────────────────┘
                         ▼
┌─ MONITOR (Ongoing) ───────────────────────────────────────┐
│ Drift detection:                                            │
│   Track YOLO confidence distribution per hour               │
│   KL divergence vs baseline distribution                    │
│   If KL > threshold: flag drift                             │
│                                                             │
│ Test-Time Adaptation:                                       │
│   BN recalibration on first 100 frames of each session      │
│   Adapts to lighting/weather without retraining             │
│                                                             │
│ Self-training loop (weekly):                                │
│   Grounding DINO labels new unlabeled frames                │
│   High-confidence pseudo-labels → expand eval set           │
│   Re-run Optuna if eval score drops >5 points               │
│                                                             │
│ Seasonal re-tune:                                           │
│   Monthly full autoresearch cycle (observe → label → evolve)│
│   Adapts to: new parked cars, construction, tree growth     │
└───────────────────────────────────────────────────────────┘
```

## Why NOT GPT-4o for Labeling

| Factor | GPT-4o | Grounding DINO + SAM + Florence-2 |
|--------|--------|-----------------------------------|
| Cost | $0.05/frame ($2.50/camera) | $0 (local) |
| Latency | 2-5s/frame (API call) | <0.5s/frame (local GPU) |
| Privacy | Frames sent to OpenAI | Never leaves device |
| Rate limit | 500 req/min | Unlimited |
| Offline | No | Yes |
| Bbox quality | Good but inconsistent format | SOTA (DINO: 46.0 mAP zero-shot) |
| Segmentation | No | SAM provides pixel-perfect masks |
| Captioning | Excellent | Florence-2: good enough for type/color |

GPT-4o is better for complex scene reasoning, but for ground truth labeling (counting + bbox + type/color), Grounding DINO + SAM is SOTA and free.

## Why Optuna over LLM-driven Hypothesis

| Factor | LLM (current) | Optuna Bayesian |
|--------|---------------|-----------------|
| Sample efficiency | Poor (random-ish) | Excellent (TPE sampler) |
| Pruning | Manual | Automatic (MedianPruner) |
| Reproducibility | Low (LLM output varies) | High (seeded RNG) |
| Parallelization | Hard | Built-in |
| History tracking | Manual logs | SQLite study database |
| Visualization | Manual | optuna.visualization.* |
| Cost | API calls ($) | $0 |

## Key Components

### 1. Auto-Labeler (Grounding DINO + SAM + Florence-2)

```python
# Local, zero-cost, privacy-preserving
def auto_label(frame_path: str) -> GroundTruth:
    # Step 1: Detect objects with text prompts
    boxes = grounding_dino.detect(
        frame_path,
        prompts=["person", "car", "truck", "SUV", "dog", "cat", "bicycle"]
    )

    # Step 2: Precise segmentation
    masks = sam.segment(frame_path, boxes)

    # Step 3: Describe each crop for type/color/make
    for box in boxes:
        crop = frame[box.y1:box.y2, box.x1:box.x2]
        caption = florence2.caption(crop)  # "silver sedan" or "person in blue jacket"

    return GroundTruth(people=..., vehicles=..., animals=...)
```

### 2. Optuna Optimizer

```python
def optimize_camera(camera_id: str, eval_set: str):
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=3),
        study_name=f"trio-{camera_id}",
        storage=f"sqlite:///autoresearch/optuna_{camera_id}.db",
    )

    def objective(trial):
        config = {
            "max_crops": trial.suggest_int("max_crops", 0, 5),
            "confidence": trial.suggest_float("confidence", 0.15, 0.45),
            "pad_ratio": trial.suggest_float("pad_ratio", 0.05, 0.40),
            "min_contour_area": trial.suggest_int("min_contour", 300, 5000, step=100),
        }
        result = run_eval(eval_set, config)
        return result.total_score

    study.optimize(objective, n_trials=20, timeout=8*3600)
    return study.best_params, study.best_value
```

### 3. Drift Detector

```python
def detect_drift(camera_id: str) -> bool:
    # Compare current YOLO confidence distribution vs baseline
    current_dist = get_recent_confidences(camera_id, hours=24)
    baseline_dist = load_baseline_confidences(camera_id)

    kl_div = kl_divergence(current_dist, baseline_dist)
    if kl_div > DRIFT_THRESHOLD:  # typically 0.1-0.3
        logger.warning("Drift detected for %s: KL=%.3f", camera_id, kl_div)
        trigger_retune(camera_id)
        return True
    return False
```

### 4. Test-Time Adaptation

```python
def adapt_to_session(model, first_n_frames=100):
    """Recalibrate BatchNorm statistics on first N frames of new session.
    No weight updates needed — just running mean/variance recalc.
    Handles: lighting changes, camera repositioning, weather shifts."""

    model.train()  # enable BN stat tracking
    with torch.no_grad():
        for frame in first_n_frames:
            model(frame)  # forward pass updates BN running stats
    model.eval()  # back to inference mode with adapted stats
```

## Tool Stack

| Component | Tool | License | Runs on M2 Pro | Cost |
|-----------|------|---------|----------------|------|
| Object detection labels | Grounding DINO | Apache 2.0 | Yes (ONNX) | $0 |
| Segmentation masks | SAM (segment-anything) | Apache 2.0 | Yes (CoreML) | $0 |
| Crop captioning | Florence-2 (0.2B) | MIT | Yes (native) | $0 |
| Hyperparameter search | Optuna | MIT | Yes | $0 |
| Drift detection | Custom (KL divergence) | — | Yes | $0 |
| Test-time adaptation | PyTorch BN recalibration | MIT | Yes | $0 |
| Study storage | SQLite | Public domain | Yes | $0 |
| Visualization | optuna.visualization | MIT | Yes | $0 |

**Total cost per camera auto-tune: $0**

## SOTA References

- **CamTuner** (NEC Labs, 2021) — RL-based camera parameter auto-tuning, +13.8% face detection
- **FastTuner** (IEEE TMC, 2025) — Multi-resolution + model tuning, +9.2% tracking accuracy
- **Grounding DINO** (IDEA Research, 2023) — 46.0 mAP zero-shot object detection
- **Florence-2** (Microsoft, 2024) — 0.2B unified VLM, MIT license
- **ODIN** (Georgia Tech) — Automated drift detection + recovery for video analytics
- **VLOD-TTA** (2025) — Test-time adaptation for VL object detectors
- **Optuna** — Bayesian hyperparameter optimization with pruning

## Implementation Plan

### Phase 1: Replace GPT-4o with Local Labeling (1 day)
- [ ] Install Grounding DINO + SAM (ONNX for M2 Pro)
- [ ] Install Florence-2 (0.2B model)
- [ ] Write auto_label.py
- [ ] Validate: compare auto-labels vs human labels on existing 50 frames
- [ ] Measure: label accuracy, speed, memory usage

### Phase 2: Optuna Integration (1 day)
- [ ] Install optuna
- [ ] Write experiment_runner.py with Optuna objective function
- [ ] Run first Optuna study on home camera eval set
- [ ] Compare: Optuna convergence vs manual autoresearch (exp2-exp4)

### Phase 3: Drift Detection (0.5 day)
- [ ] Implement KL divergence on YOLO confidence distributions
- [ ] Set threshold from baseline data
- [ ] Hook into pipeline: check drift every 100 frames
- [ ] Auto-trigger re-tune when drift detected

### Phase 4: Auto-Setup API (0.5 day)
- [ ] POST /api/cameras/{id}/auto-tune endpoint
- [ ] Wire up: observe → label → baseline → optuna → deploy
- [ ] SSE progress updates to frontend
- [ ] Frontend: "Auto-Tune" button on Devices page

### Phase 5: Test-Time Adaptation (0.5 day)
- [ ] BN recalibration on pipeline startup (first 100 frames)
- [ ] Measure impact on accuracy across day/night transition
- [ ] Enable by default if improvement >2%
