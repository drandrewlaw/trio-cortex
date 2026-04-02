# Trio Cortex — Deployment & Architecture

## Overview

Trio Cortex is the **pipeline runner** — it captures video, runs detection (YOLO) and vision-language analysis (VLM), and writes observations to the shared Neon PG database. It does not serve the frontend.

```
Cameras (HLS/RTSP/YouTube/EarthCam)
       ↓
Cortex Pipeline (GPU server)
  ├─ ffmpeg ingest
  ├─ YOLO detection → trio-core or remote
  ├─ VLM description → OpenAI-compatible API
  ├─ Memory + Synthesis (anomaly detection, patterns)
  └─ Store → Neon PG (observations, entities, patterns)
       ↓
Frontend (Next.js, Northflank) reads PG directly
```

**Frontend and cortex never talk to each other.** Both are independent PG clients.

## Quick Start

```bash
# Local dev
cp .env.example .env        # fill in VLM_API_BASE, DATABASE_URL, etc.
python -m api.server         # auto-loads .env, auto-starts pipelines

# Deploy to GPU server
gh workflow run deploy        # manual dispatch via GitHub Actions
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  GPU SERVER (Vast.ai)                                        │
│                                                              │
│  trio-cortex API server (port 11565)                         │
│  ├─ Auto-starts pipelines for all enabled cameras on boot    │
│  ├─ Auto-detects source type (HLS/RTSP/YouTube/EarthCam)    │
│  └─ Health endpoint: /health                                 │
│                                                              │
│  Pipeline process (per camera, spawned as subprocess)        │
│  ├─ ffmpeg ingest (HLS/RTSP/YouTube/EarthCam)               │
│  ├─ YOLO detect → trio-core or remote inference              │
│  ├─ VLM describe → VLM_API_BASE (OpenAI-compatible)         │
│  ├─ Memory (semantic/episodic/procedural)                    │
│  ├─ Synthesis (anomaly detection, pattern mining)            │
│  └─ Store observations → Neon PG                             │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│  NEON PG (shared database)                                   │
│  ├─ better-auth: user, session, account                      │
│  ├─ cortex: observations, tracked_entities, cameras,         │
│  │   activity_patterns, scene_profiles, stream_sessions      │
│  ├─ cameras.tenant — tenant-based ownership                  │
│  └─ billing: credit_accounts, credit_ledger, credit_topups   │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│  FRONTEND (trio-frontend, Northflank)                        │
│  Next.js + better-auth (GitHub/Google OAuth)                 │
│  ├─ Reads PG directly (no cortex proxy)                      │
│  ├─ Calls IoTeX AI Gateway for LLM (chat, reports)           │
│  ├─ Tenant isolation: user → tenant → cameras → data         │
│  └─ Domain: https://trioai.machinefi.com                     │
└─────────────────────────────────────────────────────────────┘
```

## What Cortex Owns

- Video pipeline (capture → detect → describe → memory → store)
- Pipeline auto-start on server boot (reads enabled cameras from PG)
- Source type auto-detection (earthcam://, youtube, rtsp://, .m3u8)
- Observation storage in Neon PG
- Frame capture and serving

## What Cortex Does NOT Own

- User auth (better-auth on frontend)
- Console APIs (events, insights, analytics — all on frontend)
- LLM chat/reports (frontend calls IoTeX gateway directly)
- Billing/credits (Polar on frontend)
- Camera CRUD (frontend writes to PG, cortex reads)

## Data Flow

1. **Frontend** creates camera in PG (`cameras` table with `tenant` ownership)
2. **Cortex** auto-starts pipeline for enabled cameras on boot
3. **Pipeline** captures frames, runs YOLO + VLM, writes observations to PG
4. **Frontend** reads observations from PG, displays in UI
5. **Camera management**: frontend sets `enabled=0` or deletes → cortex stops pipeline

## CI/CD

**CI** runs on every push to `main`:
- Lint (ruff) + import check + ~98 tests

**Deploy** is manual dispatch only (GitHub Actions → "Run workflow"):
- Rsyncs code to Vast.ai GPU server via SSH
- Health check on port 11565

```
push to main → CI (lint + tests)
manual trigger → Deploy (rsync to Vast.ai + health check)
```

## Environment Variables

### Server (.env)

| Var | Required | Description |
|-----|----------|-------------|
| `DATABASE_URL` | Yes (prod) | Neon PG connection string |
| `VLM_API_BASE` | Yes | Vision LLM endpoint (OpenAI-compatible) |
| `VLM_API_KEY` | Yes | Vision LLM API key |
| `VLM_MODEL` | Yes | e.g. `Qwen/Qwen2.5-VL-7B-Instruct` |
| `TRIO_INFERENCE_URL` | No | Trio-core URL for YOLO+VLM. Overrides VLM_API_BASE |
| `LLM_BASE_URL` | No | Default: `https://gateway.iotex.ai/v1` |
| `LLM_API_KEY` | No | IoTeX gateway key (for cortex LLM features) |
| `LLM_MODEL` | No | Default: `gemini-2.5-flash` |
| `TRIO_DB_PATH` | No | Default: `data/trio_console.db` (SQLite fallback) |
| `TRIO_TOKEN_SECRET` | No | HMAC secret for demo auth tokens |
| `TRIO_HOST` | No | Default: `0.0.0.0` |
| `TRIO_PORT` | No | Default: `8000` |
| `CORS_ORIGINS` | No | Default: `*` |

### Local dev

```bash
cp .env.example .env
# Fill in: VLM_API_BASE, VLM_API_KEY, VLM_MODEL
# Optional: DATABASE_URL (for PG instead of SQLite)
python -m api.server   # auto-loads .env, auto-starts pipelines
```

## GitHub Secrets (Cortex repo)

| Secret | Purpose |
|--------|---------|
| `VAST_SSH_KEY` | SSH private key for Vast.ai GPU server |
| `VAST_SSH_HOST` | Vast.ai server hostname |
| `VAST_SSH_PORT` | SSH port |
| `VAST_SSH_USER` | SSH user |

## Pipeline Auto-Start

On server boot, cortex:
1. Clears stale PID tracking from previous run
2. Reads all cameras from PG (`SELECT * FROM cameras WHERE enabled=1`)
3. Auto-detects source type from URL:
   - `earthcam://key` → EarthCam with token refresh
   - `youtube.com/...` → YouTube via yt-dlp
   - `rtsp://...` → RTSP stream
   - `*.m3u8` → HLS stream
4. Spawns `pipeline_unified.py` subprocess per camera
5. Logs: `/tmp/trio_pipe_{camera_id}.log`

## Camera Ownership (Tenant Model)

```sql
-- cameras table
ALTER TABLE cameras ADD COLUMN tenant TEXT;
CREATE INDEX idx_cameras_tenant ON cameras(tenant);

-- users table (better-auth)
-- user.tenant = 't_{user_id_prefix}' (auto-generated on sign-up)
```

- Each user belongs to a tenant (auto-created, unique per user)
- Each camera belongs to a tenant
- Frontend scopes ALL queries by tenant
- Cortex processes all enabled cameras regardless of tenant

## Useful Commands

```bash
# Deploy (manual)
gh workflow run deploy --repo machinefi/trio-cortex

# Check GPU server health
ssh -p <port> <user>@<host> "curl -sf http://127.0.0.1:11565/health"

# View pipeline logs
ssh -p <port> <user>@<host> "tail -f /tmp/trio_pipe_cam_*.log"

# Check running pipelines
ssh -p <port> <user>@<host> "ps aux | grep pipeline_unified"

# Local dev
python -m api.server          # starts server + auto-starts pipelines
```

## Frontend Deployment (Northflank)

Frontend is a separate repo (`machinefi/trio-frontend`) deployed on Northflank.

- **Domain**: https://trioai.machinefi.com
- **Auth**: GitHub + Google OAuth (machinefi org apps)
- **Database**: Same Neon PG as cortex
- **LLM**: IoTeX AI Gateway (gemini-2.5-flash)
- **Build**: Docker (pnpm)
- **CD**: Auto-deploy on push to main

### Northflank env vars

| Var | Value |
|-----|-------|
| `DATABASE_URL` | Neon PG connection string |
| `BETTER_AUTH_SECRET` | Auth signing secret |
| `BETTER_AUTH_URL` | `https://trioai.machinefi.com` |
| `NEXT_PUBLIC_WEBSITE_URL` | `https://trioai.machinefi.com` |
| `GITHUB_CLIENT_ID` | OAuth app (machinefi org) |
| `GITHUB_CLIENT_SECRET` | OAuth secret |
| `GOOGLE_CLIENT_ID` | Google OAuth |
| `GOOGLE_CLIENT_SECRET` | Google OAuth |
| `LLM_BASE_URL` | `https://gateway.iotex.ai/v1` |
| `LLM_API_KEY` | IoTeX gateway key |
| `LLM_MODEL` | `gemini-2.5-flash` |
| `POLAR_ACCESS_TOKEN` | Billing (Polar) |

Manage via Northflank CLI:
```bash
northflank update service runtime-environment --projectId trio --serviceId trio-frontend -i '{"runtimeEnvironment": {...}}'
```

### DNS

`trioai.machinefi.com` → CNAME → `trioai.machinefi.com.core-dhtz.dns.northflank.app` (Cloudflare DNS, no proxy)
