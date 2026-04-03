# Trio Cortex — Deployment & Architecture

## Overview

Trio Cortex is the **pipeline runner** — it captures video, runs detection (YOLO), V-JEPA scene encoding, and vision-language analysis (VLM), and writes observations to the shared PG database. It does not serve the frontend.

```
Cameras (HLS/RTSP/YouTube/EarthCam)
       ↓
Cortex Pipeline (GPU server, Vast.ai)
  ├─ ffmpeg ingest
  ├─ YOLO detection → trio-core (local GPU)
  ├─ V-JEPA encoding → CUDA (768-dim scene vectors)
  ├─ VLM description → trio-core (Qwen2.5-VL-7B)
  ├─ Memory + Synthesis (anomaly detection, patterns)
  └─ Store → Hetzner PG (observations, entities, patterns)
       ↓
Frontend (Next.js, Northflank) reads PG directly
```

**Frontend and cortex never talk to each other.** Both are independent PG clients.

## Infrastructure

| Component | Where | Domain/IP |
|-----------|-------|-----------|
| **GPU Server** | Vast.ai (RTX 3090, LA) | `ssh -p 17678 root@ssh8.vast.ai` |
| **Cloudflare Tunnel** | Vast.ai → CF edge | `https://trio-relay.machinefi.com` |
| **Database** | Hetzner PG (Hillsboro, OR) | `5.78.204.198:5432` |
| **Relay Server** | Hetzner VPS (Nuremberg) | `178.104.142.78` |
| **Frontend** | Northflank | `https://trioai.machinefi.com` |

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
│  GPU SERVER (Vast.ai, RTX 3090)                              │
│                                                              │
│  trio-core (port 11565)                                      │
│  ├─ Qwen2.5-VL-7B loaded in 16GB VRAM                       │
│  ├─ YOLO v10n object detection                               │
│  └─ Health: /health                                          │
│                                                              │
│  trio-cortex API (port 8000)                                 │
│  ├─ Auto-starts pipelines for enabled cameras from PG        │
│  ├─ Auto-detects source type (HLS/RTSP/YouTube/EarthCam)     │
│  └─ Health: /health                                          │
│                                                              │
│  Pipeline process (per camera, subprocess)                   │
│  ├─ ffmpeg ingest                                            │
│  ├─ YOLO detect (1ms/frame, CPU)                             │
│  ├─ V-JEPA encode (50ms/frame, CUDA) → 768-dim vectors      │
│  ├─ VLM describe (20s/call, GPU) — gated by YOLO + V-JEPA   │
│  ├─ Memory + Synthesis                                       │
│  └─ Store → PG (observations, vjepa_vectors)                 │
│                                                              │
│  Cloudflare Tunnel (HTTP/2, named)                           │
│  └─ trio-relay.machinefi.com → localhost:8000                │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│  HETZNER PG (5.78.204.198, Hillsboro OR)                     │
│  ├─ better-auth: user, session, account                      │
│  ├─ cortex: observations, vjepa_vectors, tracked_entities,   │
│  │   activity_patterns, scene_profiles, cameras              │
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

## CI/CD

**CI** runs on every push to `main`:
- Lint (ruff) + import check + ~98 tests

**Deploy** is manual dispatch only (GitHub Actions → "Run workflow"):

```
push to main → CI (lint + tests)
manual trigger → Deploy:
  1. Rsync code to Vast.ai
  2. start.sh restart:
     - Keeps trio-core VLM warm (no model reload)
     - Keeps Cloudflare tunnel running (no downtime)
     - Kills old pipelines + API
     - Restarts API (auto-starts pipelines from PG)
  3. Health check (VLM, API, pipelines, tunnel)
```

**What gets restarted on deploy:**
- Cortex API process ← restarted
- Pipeline subprocesses ← killed and re-spawned
- Trio-core VLM ← kept warm (16GB model stays in VRAM)
- Cloudflare tunnel ← kept running (no interruption)

**Brief downtime:** ~15s while API restarts and pipelines re-launch.

## Cloudflare Tunnel

Named tunnel `trio` with permanent domain `trio-relay.machinefi.com`.

- **Protocol:** HTTP/2 over TCP (QUIC/UDP blocked on Vast.ai)
- **Config:** `/root/.cloudflared/config.yml`
- **Credentials:** `/root/.cloudflared/<tunnel-id>.json`
- **Tunnel ID:** `fba48b89-39db-44b5-a975-1ac256439d80`

```bash
# Check tunnel status
curl https://trio-relay.machinefi.com/health

# Restart tunnel manually (if needed)
pkill -f cloudflared
cloudflared tunnel --protocol http2 run trio > /tmp/cf_named_tunnel.log 2>&1 &
```

The tunnel does NOT need to be restarted during deploys. It stays alive and proxies to the new API process after restart.

## V-JEPA Pipeline

Every frame goes through YOLO + V-JEPA. VLM only runs when triggered:

```
Every frame:
  YOLO (1ms, CPU)    → object counts
  V-JEPA (50ms, GPU) → 768-dim scene vector → stored in PG

VLM triggered when:
  - YOLO count changed (new person/vehicle)
  - V-JEPA change_score > 0.015 (scene visually shifted)
  - V-JEPA anomaly_score > 0.05 (scene abnormal vs baseline)
  - Periodic refresh (every 10 unchanged frames)

Result: ~80% of VLM calls saved on stable scenes
```

## Environment Variables

### Server (passed via CD or .env)

| Var | Required | Description |
|-----|----------|-------------|
| `DATABASE_URL` | Yes | Hetzner PG connection string |
| `VLM_API_BASE` | Auto | Set by start.sh to `http://localhost:11565/v1` |
| `VLM_MODEL` | Auto | `Qwen/Qwen2.5-VL-7B-Instruct` |
| `TRIO_MODEL` | Auto | Same as VLM_MODEL |
| `CORS_ORIGINS` | Auto | `*` |

### GitHub Secrets

| Secret | Purpose |
|--------|---------|
| `VAST_SSH_KEY` | SSH private key for Vast.ai |
| `VAST_SSH_HOST` | `ssh8.vast.ai` |
| `VAST_SSH_PORT` | `17678` |
| `VAST_SSH_USER` | `root` |
| `DATABASE_URL` | Hetzner PG connection string |

**Note:** When Vast.ai instance changes, update `VAST_SSH_HOST`, `VAST_SSH_PORT`, and add the deploy SSH key to the new instance.

## Pipeline Auto-Start

On server boot (`start.sh` or API startup), cortex:
1. Reads all cameras from PG (`SELECT * FROM cameras WHERE enabled=1`)
2. Auto-detects source type from URL:
   - `earthcam://key` → EarthCam with token refresh
   - `youtube.com/...` → YouTube via yt-dlp
   - `rtsp://...` → RTSP stream
   - `*.m3u8` → HLS stream
3. Spawns `pipeline_unified.py` subprocess per camera
4. Logs: `/tmp/trio_pipe_{camera_id}.log`

## Camera Streaming (NAT cameras)

For cameras behind NAT (no public IP), use HTTP video relay via Cloudflare tunnel:

```
Camera (LAN) → User's CLI (ffmpeg) → HTTP POST MPEGTS → trio-relay.machinefi.com → cortex
```

Tested: 7+ hours continuous streaming, 1.4GB transferred, zero errors.
See `docs/camera-relay-test.md` for details.

## Useful Commands

```bash
# Deploy (manual)
gh workflow run deploy --repo machinefi/trio-cortex

# Deploy code only (no restart)
gh workflow run deploy --repo machinefi/trio-cortex -f restart_api=false

# SSH to GPU server
ssh -p 17678 root@ssh8.vast.ai

# Check health via tunnel
curl https://trio-relay.machinefi.com/health

# View pipeline logs
ssh -p 17678 root@ssh8.vast.ai "tail -f /tmp/trio_pipe_cam_*.log"

# Check running pipelines
ssh -p 17678 root@ssh8.vast.ai "ps aux | grep pipeline_unified | grep -v grep"

# Check GPU usage
ssh -p 17678 root@ssh8.vast.ai "nvidia-smi"

# Manual restart (on server)
DATABASE_URL='...' bash /workspace/trio-cortex/deploy/start.sh          # full start
DATABASE_URL='...' bash /workspace/trio-cortex/deploy/start.sh restart  # keep VLM warm

# Local dev
python -m api.server
```

## Frontend Deployment (Northflank)

Frontend is a separate repo (`machinefi/trio-frontend`) deployed on Northflank.

- **Domain**: https://trioai.machinefi.com
- **Auth**: GitHub + Google OAuth (machinefi org apps)
- **Database**: Same Hetzner PG as cortex
- **LLM**: IoTeX AI Gateway (gemini-2.5-flash)
- **CD**: Auto-deploy on push to main

### DNS

| Domain | Points to | Purpose |
|--------|-----------|---------|
| `trioai.machinefi.com` | Northflank | Frontend |
| `trio-relay.machinefi.com` | Cloudflare tunnel → Vast.ai | Cortex API + video relay |
