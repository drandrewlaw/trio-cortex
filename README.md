# Trio Cortex — Cognitive Video Intelligence Pipeline

Turns any camera feed into structured intelligence. Runs YOLO detection, V-JEPA 2.1 scene encoding, and VLM semantic extraction through a 6-layer cognitive pipeline with memory, synthesis, and anomaly detection.

This is the pipeline runner and API server for the Trio system — it captures video, runs inference via trio-core, and writes observations to a shared PostgreSQL database.

## System Context

Trio is three independent services sharing a PostgreSQL database:

```
trio-core (inference)       trio-cortex (this repo)       trio-console (frontend)
port 11565                  port 8000                      Northflank
┌──────────────────┐        ┌──────────────────────┐       ┌──────────────────┐
│ VLM + YOLO       │◄─HTTP──│ Pipeline orchestrator │       │ Next.js dashboard│
│ loaded once in   │        │ + FastAPI API server  │       │ reads PG directly│
│ GPU VRAM         │        │ + stream management   │       │ no cortex contact│
└──────────────────┘        └──────────┬───────────┘       └────────┬─────────┘
                                       │                            │
                                       ▼                            ▼
                                  PostgreSQL (Hetzner) ◄────────────┘
                                  observations, entities, patterns, cameras
```

**Key rule: cortex and console never talk to each other.** Both are independent PG clients.

## Architecture

```
 ═══════════════════════════════════════════════════════════════════════════════════════
 CAPTURE
       │
       ├─ RTSP ───────── ffmpeg subprocess, RTSP/TCP, persistent connection
       │                 rescale + fps filter → MPEG-TS pipe → MediaBuffer
       │                 auto-reconnect on drop
       │
       ├─ HLS ─────────── yt-dlp resolves page URL → direct .m3u8 stream URL
       │                 ffmpeg HTTP ingest with auto-URL-refresh on expiry
       │                 probe 256KB + analyze 1s → MPEG-TS pipe → MediaBuffer
       │
       ├─ YouTube ─────── yt-dlp extracts stream URL (≤720p, rate-limit detection)
       │                 cookie rotation on 429/bot checks
       │                 delegates to FfmpegHttpIngest → MPEG-TS pipe
       │
       ├─ EarthCam ────── earthcam_proxy fetches HLS URL with auto token refresh
       │                 token refresh loop every 20min (tokens expire)
       │                 delegates to FfmpegHttpIngest → MPEG-TS pipe
       │
       ├─ HTTP relay ──── POST /api/stream/ingest (MPEG-TS body from LAN camera)
       │                 direct write to MediaBuffer, 15s idle timeout
       │                 for cameras behind NAT via Cloudflare tunnel
       │
       ├─ HTTP (MJPEG) ── auto-detected from http:// URLs
       │                 FfmpegHttpIngest → same MPEG-TS pipeline
       │
       └─ File ────────── cv2.read() loop, for testing/benchmarking
       │
       ▼
  MediaBuffer (thread-safe ring, keyframe-aligned) → frame_bgr + jpeg
       │
       │
 ══════╪════════════════════════════════════════════════════════════════════════════════
       │
       ├──────────────────────┬──────────────────────┐
       ▼                      ▼                      │
  DETECT                   V-JEPA 2.1               │
  trio-core ~50ms          50ms GPU                 │
  YOLO v10n 2×2+NMS       768-dim scene vector      │
  → counts, bboxes,       change_score +            │
    crops                  anomaly_score             │
       │                      │                      │
       └──────────┬───────────┘                      │
                  ▼                                  │
         VLM triggered?                              │
         count ∆ │ scene ∆ │ anomaly                 │
                  │                                  │
          ┌───────┴───────┐                          │
          NO              YES                        │
          │               │                          │
          │    ═══════════╪═════════════════════     │
          │    DESCRIBE  trio-core ~20s              │
          │    crop-then-describe (×3 max crops)     │
          │      crop₁ → "black Tesla Model Y SUV"  │
          │      crop₂ → "person 30s, blue jacket"  │
          │    + full scene JSON entities            │
          │               │                          │
          │    ═══════════╪═════════════════════     │
          │    REMEMBER   (CoALA 4-layer memory)     │
          │    Working  ← last 5 observations        │
          │    Episodic ← timestamped events         │
          │    Semantic ← known entities + baselines  │
          │    Procedural ← anomaly rules            │
          │    Memory Agent: ADD / UPDATE / DELETE    │
          │               │                          │
          │    ═══════════╪═════════════════════     │
          │    ASSESS     (World Model)              │
          │    expected state vs actual state        │
          │    "Unknown vehicle at night" → HIGH     │
          │    "Regular BMW parked"      → INFO      │
          │    Entity Tracker → Routine Extractor    │
          │    → Scene Predictor → Comparator → LLM │
          │               │                          │
          └───────┬───────┘──────────────────────────┘
                  ▼
 ══════════════════════════════════════════════════════════════════════════════════════
 STORE                                                             ~7ms
       │
       ├─► PostgreSQL: observations, entities, patterns, vjepa_vectors
       ├─► Disk:        JPEG frames + latest.jpg snapshot
       └─► memory_store/: per-camera JSON (semantic, episodic, procedural)
                  │
 ══════════════════════════════════════════════════════════════════════════════════════
 SYNTHESIS  (async, multi-timescale)              "what does it mean"
       │
       ├─ Real-time ── Anomaly Scorer + Dwell Tracker
       ├─ Hourly ───── Baseline Engine (Welford's μ/σ per camera/hour/dow)
       ├─ Daily ────── Pattern Miner (FP-Growth → "delivery at 3:30pm every weekday")
       └─ Weekly ───── LLM Synthesizer → daily digest, weekly report, proactive alerts
                  │
                  ▼
 ══════════════════════════════════════════════════════════════════════════════════════
 OUTPUT
       │
       └─► insights · alerts · digests · known entities · scene summaries
```

V-JEPA 2.1 gates VLM calls — saves ~80% of VLM compute on static scenes. The expensive VLM only runs when something meaningful changed.

Every API endpoint is tenant-isolated (`home/xyzz` sees only `cam_home_front`; `foottraffic/1234` sees only `cam_timessquare`).

**Capacity (Vast.ai RTX 3090):** trio-core uses ~4.3GB GPU VRAM. Each pipeline adds ~80MB RAM. Practical limit: 5–10 active cameras (VLM throughput-bound at ~20s/event). Scale by adding more trio-core instances on additional GPUs.

## Repo Structure

```
cortex/                    Core cognitive engine
  db/                      Database layer (SQLite ↔ PostgreSQL abstraction)
  memory/                  4-layer agent memory (working/episodic/semantic/procedural)
  synthesis/               Intelligence: baseline, dwell tracking, pattern mining, insights
  insights/                Per-domain extraction (vehicles, demographics, security)
  context/                 VLM prompt enrichment (weather, geocoding, timezone)
  analytics/               Aggregation + anomaly scoring
  stream/                  Stream orchestrator, providers, media buffer
  config.py                pydantic-settings from env vars
  entity_tracker.py        Entity Re-ID via appearance + spatial matching
  world_model.py           JEPA-inspired scene prediction + anomaly detection
  source_resolver.py       Auto-detect source type from URL
  inference.py             Shared inference runtime (YOLO + V-JEPA in-process)
  llm.py                   LLM client (IoTeX AI Gateway / OpenAI-compatible)

api/                       FastAPI application (port 8000)
  server.py                App factory — lifespan, router registration, auto-start pipelines
  routers/                 15 routers: cameras, events, alerts, chat, intelligence,
                           insights, analytics, reports, stream, auth, entities, metrics

pipeline_unified.py        Standalone pipeline runner (CLI, any source)
api.py                     Secondary knowledge graph API (port 8001, standalone)
earthcam_proxy.py          EarthCam HLS proxy + token refresh

autoresearch/              Self-tuning eval harness (Optuna + Grounding DINO + SAM)
deploy/                    Production deployment scripts + DEPLOYMENT.md
migrations/                Database schema migrations (yoyo, 9 migrations)
scripts/                   Utility scripts (DB migrate, eval, stream client)
tests/                     pytest suite (~40 files)
docs/                      Design docs (VLM gating, DB schema, alert rules, V-JEPA)
```

## Quick Start

### Prerequisites

- Python 3.12+
- ffmpeg (`brew install ffmpeg`)
- Running [trio-core](https://github.com/machinefi/trio-core) instance (VLM + YOLO inference server)
- PostgreSQL (production) or SQLite (local dev default)

### Local Development

```bash
# 1. Configure environment
cp .env.example .env
# Edit .env — at minimum set LLM_API_KEY and TRIO_INFERENCE_URL

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run database migrations
./scripts/db_migrate.sh

# 4. Start the API server (auto-loads .env, auto-starts pipelines from DB)
python -m api.server
```

### Run a Single Pipeline

```bash
# RTSP camera
python pipeline_unified.py --source rtsp \
  --rtsp-url "rtsp://user:pass@192.168.1.100/stream" \
  --camera-id cam_front --camera-name "Front Door" --hours 24

# EarthCam
python pipeline_unified.py --source earthcam --earthcam-id timessquare \
  --camera-id cam_timessquare --camera-name "Times Square" --hours 24

# HLS stream
python pipeline_unified.py --source hls \
  --hls-url "https://example.com/stream.m3u8" \
  --camera-id cam_hls --camera-name "HLS Feed" --hours 8

# YouTube Live
python pipeline_unified.py --source youtube \
  --youtube-url "https://www.youtube.com/live/xxxxx" \
  --camera-id cam_yt --camera-name "YouTube Live" --hours 8

# Local video file (testing/benchmarking)
python pipeline_unified.py --source file --file video.mp4 \
  --camera-id cam_test --camera-name "Test" --hours 1
```

## Pipeline Sources

| Source | Example | Notes |
|--------|---------|-------|
| RTSP | `rtsp://...` | ffmpeg persistent ingest, MOG2 motion detection, auto-reconnect |
| HLS | `*.m3u8` | Direct HLS streams via ffmpeg |
| HTTP stream | `http://...` | MJPEG, MPEG-TS, or any ffmpeg-compatible HTTP stream |
| YouTube | `youtube.com/...` | Resolved via yt-dlp to direct stream URL |
| EarthCam | `earthcam://key` | HLS with automatic token refresh |
| HTTP relay | MPEG-TS POST | For cameras behind NAT — relayed via Cloudflare tunnel |
| File | local path | Video file for testing and benchmarking |
| USB Webcam | device index `0` | Local webcam via OpenCV |

Source type is auto-detected from URL by `cortex/source_resolver.py`. API auto-start spawns the correct provider per camera.

## Environment Configuration

Copy `.env.example` to `.env` and configure. Key variables:

| Variable | Required | Description |
|----------|----------|-------------|
| `LLM_API_KEY` | Yes | IoTeX AI Gateway or any OpenAI-compatible key |
| `LLM_BASE_URL` | Auto | Defaults to `https://gateway.iotex.ai/v1` |
| `LLM_MODEL` | Auto | Defaults to `gemini-2.5-flash` |
| `DATABASE_URL` | Prod | PostgreSQL connection string (Hetzner) |
| `TRIO_DB_PATH` | Dev | SQLite path when no `DATABASE_URL` set |
| `TRIO_INFERENCE_URL` | Auto | trio-core inference server, defaults to `http://localhost:11565` |
| `TRIO_HOST` / `TRIO_PORT` | Auto | API server bind, defaults `0.0.0.0:8000` |
| `CORS_ORIGINS` | Auto | Defaults `*` |

## API Endpoints

The FastAPI server exposes these endpoint groups:

| Group | Endpoints | Purpose |
|-------|-----------|---------|
| **Cameras** | `/api/cameras` | CRUD, registration, snapshot, stream management |
| **Events** | `/api/events` | Observation queries, filtering |
| **Alerts** | `/api/alerts` | Alert rules, history, auto-evaluation |
| **Intelligence** | `/api/intelligence/*` | Scene summary, entity feed, briefs |
| **Insights** | `/api/insights` | Synthesis-generated intelligence |
| **Analytics** | `/api/analytics` | Aggregated metrics per camera |
| **Reports** | `/api/reports` | Report generation and export |
| **Chat** | `/api/chat` | Server-side chat history (Ask Trio) |
| **Stream** | `/api/stream` | Stream session CRUD, HTTP ingest |
| **System** | `/health`, `/api/metrics` | Health check, Prometheus-style metrics |

Swagger docs available at `/docs` when the server is running.

## Testing

```bash
# Run all tests
pytest tests/ -x -q --timeout=30 -k "not whip"

# Run a single test file
pytest tests/test_entity_tracker.py

# Lint
ruff check --select=E9,F63,F7,F82 api/ cortex/
```

Test suite: ~40 files, pytest + pytest-asyncio. CI runs offline with `TRIO_DB_PATH=/tmp/trio_test.db` and `TRIO_INFERENCE_URL=""` (no GPU or trio-core needed).

## Deployment

See [`deploy/DEPLOYMENT.md`](deploy/DEPLOYMENT.md) for full infrastructure details.

**Summary:**

| Component | Where | Purpose |
|-----------|-------|---------|
| GPU Server | Vast.ai (RTX 3090) | trio-core + trio-cortex + pipelines |
| Database | Hetzner (Hillsboro, OR) | Shared PostgreSQL |
| Frontend | Northflank | trio-console (separate repo) |
| Tunnel | Cloudflare | `trio-relay.machinefi.com` → GPU server |

**CI/CD:**
- **CI** — automatic on every push/PR to `main`: ruff lint + pytest (~98 tests)
- **Deploy** — manual dispatch only: `gh workflow run deploy`
  - rsync code to Vast.ai → restart cortex API → health check
  - trio-core VLM stays warm across deploys (~15s downtime)

```bash
# Deploy (manual)
gh workflow run deploy --repo machinefi/trio-cortex

# Deploy code only (no restart)
gh workflow run deploy --repo machinefi/trio-cortex -f restart_api=false

# SSH to GPU server
ssh -p 17678 root@ssh8.vast.ai

# Health check via tunnel
curl https://trio-relay.machinefi.com/health

# View pipeline logs on server
ssh -p 17678 root@ssh8.vast.ai "tail -f /tmp/trio_pipe_cam_*.log"
```

## Further Reading

| Document | Description |
|----------|-------------|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Full system architecture, 4-layer cognitive model, world model design |
| [`GLOSSARY.md`](GLOSSARY.md) | Standardized metric definitions (Frigate/Verkada conventions) |
| [`TODO.md`](TODO.md) | Current roadmap and priorities |
| [`deploy/DEPLOYMENT.md`](deploy/DEPLOYMENT.md) | Production infrastructure, CI/CD, tunnel config, commands |
| [`docs/vlm-gating-logic.md`](docs/vlm-gating-logic.md) | How YOLO + V-JEPA gate VLM calls |
| [`docs/vjepa-architecture.md`](docs/vjepa-architecture.md) | V-JEPA 2.1 integration details |
| [`docs/database-schema.md`](docs/database-schema.md) | PostgreSQL schema reference |
| [`docs/alert-rules.md`](docs/alert-rules.md) | Alert rule configuration |
