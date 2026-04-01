# Trio Cortex — Deployment & Architecture

## Quick Start

```bash
# Local dev
cp .env.example .env        # fill in LLM_API_KEY, DATABASE_URL, etc.
python -m api.server         # auto-loads .env

# Deploy to production
git push origin main         # CI runs → deploy triggers automatically
```

## CI/CD Pipeline

Every push to `main`:

1. **CI** — lint (ruff), import check, 98 tests
2. **Deploy** (only if CI passes) — rsync code, write env, restart service, health check

```
push to main → CI (lint + tests) → Deploy (rsync + env + restart + health)
                    ↓ fail              ↓ fail
                  skip deploy        alert in GitHub Actions
```

Manual deploy: GitHub Actions → Deploy → "Run workflow" button.

## Environment Variables

Production env is stored as the `DEPLOY_ENV` GitHub secret. The deploy workflow writes it to `/etc/trio-cortex.env` on the droplet.

### Updating env vars

**Option A — via GitHub (recommended, persists across deploys):**
```bash
# Edit the secret in GitHub UI: Settings → Secrets → DEPLOY_ENV
# Or from CLI:
gh secret set DEPLOY_ENV --repo machinefi/trio-cortex < my-env-file
# Then trigger a deploy (push or manual)
```

**Option B — quick edit on server (does NOT persist across deploys):**
```bash
ssh root@143.110.224.166 "nano /etc/trio-cortex.env"
ssh root@143.110.224.166 "systemctl restart trio-cortex"
# Remember to sync back to GitHub secret afterward
```

### Variable Reference

| Var | Required | Description |
|-----|----------|-------------|
| `DATABASE_URL` | Yes (prod) | Neon PG connection string. Omit for SQLite (local dev) |
| `LLM_API_KEY` | Yes | IoTeX AI Gateway key (or any OpenAI-compatible provider) |
| `LLM_BASE_URL` | No | Default: `https://gateway.iotex.ai/v1` |
| `LLM_MODEL` | No | Default: `gemini-2.5-flash` |
| `VLM_API_BASE` | Yes (pipeline) | Vision LLM endpoint (OpenAI-compatible) |
| `VLM_API_KEY` | Yes (pipeline) | Vision LLM key |
| `VLM_MODEL` | Yes (pipeline) | e.g. `Qwen/Qwen2.5-VL-7B-Instruct` |
| `TRIO_INFERENCE_URL` | No | Trio-core URL for YOLO+VLM. If set, overrides VLM_API_BASE for pipeline |
| `TRIO_DB_PATH` | No | Default: `data/trio_console.db` (SQLite for cameras/alerts/chat) |
| `TRIO_TOKEN_SECRET` | No | HMAC secret for demo auth tokens. Auto-generated if unset |
| `TRIO_HOST` | No | Default: `0.0.0.0` |
| `TRIO_PORT` | No | Default: `8000` |
| `CORS_ORIGINS` | No | Default: `*` |

### Local dev (.env)

```bash
cp .env.example .env
# Fill in at minimum: LLM_API_KEY
# Optional: DATABASE_URL (for PG instead of SQLite)
```

The server auto-loads `.env` from repo root via `python-dotenv`.

## Infrastructure

**Droplet**: DO `s-2vcpu-2gb` ($18/mo), SFO3, Ubuntu 24.04

| Component | Location |
|-----------|----------|
| Code | `/opt/trio-cortex/` |
| Env file | `/etc/trio-cortex.env` |
| SQLite DB | `/opt/trio-cortex/data/trio_console.db` |
| Frames | `/opt/trio-cortex/data/frames/` |

**Two systemd services:**
- `trio-cortex.service` — FastAPI API server (port 8000, nginx on 80)
- `trio-pipeline-truckee.service` — HLS pipeline for truckee camera

## System Boundary

```
┌─────────────────────────────────────────────────────────────┐
│  VLM INFERENCE (Cloudflare tunnel / Vast.ai / trio-core)    │
│  Qwen2.5-VL-7B or similar — vision scene description       │
└──────────────────────┬──────────────────────────────────────┘
                       │ OpenAI-compatible API
                       │
┌──────────────────────▼──────────────────────────────────────┐
│  DO DROPLET (143.110.224.166)                                │
│                                                              │
│  trio-cortex API server (port 8000)                          │
│  ├─ Auth: validates better-auth sessions from Neon PG        │
│  ├─ Console APIs: events, cameras, chat, alerts, reports,    │
│  │   metrics, insights, intelligence                         │
│  ├─ Chat/Reports/Insights → IoTeX AI Gateway (gemini-2.5)    │
│  └─ Stream management (start/stop/list)                      │
│                                                              │
│  Pipeline process (per camera)                               │
│  ├─ HLS/RTSP/YouTube ingest via ffmpeg                       │
│  ├─ YOLO detect → trio-core or disabled                      │
│  ├─ VLM describe → VLM_API_BASE                              │
│  ├─ Memory (semantic/episodic/procedural)                    │
│  ├─ Synthesis (anomaly detection, pattern mining)            │
│  └─ Store observations → Neon PG                             │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│  NEON PG (shared database)                                   │
│  ├─ better-auth: user, session, account (frontend owns)      │
│  ├─ cortex: observations, tracked_entities, cameras,         │
│  │   activity_patterns, scene_profiles, stream_sessions      │
│  └─ billing: credit_accounts, credit_ledger, credit_topups   │
└─────────────────────────────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│  IOTEX AI GATEWAY (gateway.iotex.ai)                         │
│  gemini-2.5-flash — chat, reports, insights, entity extract  │
│  OpenAI-compatible, pay-per-use                              │
└─────────────────────────────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│  FRONTEND (trio-frontend, Northflank/Vercel)                 │
│  Next.js + better-auth (GitHub/Google OAuth)                 │
│  Proxies /api/* → cortex droplet via NEXT_PUBLIC_API_URL     │
│  Stores session token → sends as Bearer to cortex            │
└─────────────────────────────────────────────────────────────┘
```

## What Cortex Owns vs Doesn't

**Cortex owns:**
- Video pipeline (capture → detect → describe → memory → store)
- Console APIs (all `/api/*` endpoints)
- Session token validation (reads better-auth's PG tables, doesn't write)
- LLM orchestration (chat, reports, insights via IoTeX gateway)
- Observation storage in Neon PG

**Cortex does NOT own:**
- User registration/OAuth (better-auth on frontend)
- ML inference (external VLM provider)
- Billing/credits (Polar on frontend)
- Frontend rendering

## GitHub Secrets

| Secret | Purpose |
|--------|---------|
| `DEPLOY_SSH_KEY` | ED25519 private key for SSH to droplet |
| `DEPLOY_HOST` | Droplet IP (`143.110.224.166`) |
| `DEPLOY_USER` | SSH user (`root`) |
| `DEPLOY_ENV` | Full `/etc/trio-cortex.env` contents |

## First-Time Server Setup

```bash
# 1. Provision a DO droplet (Ubuntu 24.04, 2GB+)
# 2. SSH in and run setup script:
scp deploy/setup.sh root@<IP>:/tmp/
ssh root@<IP> "bash /tmp/setup.sh"

# 3. Set env vars (or let CD handle it):
ssh root@<IP> "nano /etc/trio-cortex.env"

# 4. Add SSH keys for team members:
ssh root@<IP> "echo 'ssh-ed25519 AAAA... user@host' >> /root/.ssh/authorized_keys"
```

## Useful Commands

```bash
# Service status
ssh root@143.110.224.166 "systemctl status trio-cortex"
ssh root@143.110.224.166 "systemctl status trio-pipeline-truckee"

# Logs
ssh root@143.110.224.166 "journalctl -u trio-cortex -f"
ssh root@143.110.224.166 "journalctl -u trio-pipeline-truckee -f"

# Health
curl http://143.110.224.166/health

# Resource usage
ssh root@143.110.224.166 "free -h && df -h /"

# Manual deploy (from repo root)
bash deploy/deploy.sh          # code + restart API
bash deploy/deploy.sh --all    # + restart pipeline
bash deploy/deploy.sh --deps   # + install new pip deps
```
