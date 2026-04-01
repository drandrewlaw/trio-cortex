# Trio Cortex — Deployment & Architecture

## Deployment

**Droplet**: DO `s-2vcpu-2gb` ($18/mo) at `143.110.224.166`, SFO3, Ubuntu 24.04

```
/opt/trio-cortex/          — code (rsync from repo, private)
/etc/trio-cortex.env       — all secrets and config
/data/trio_console.db      — local SQLite (EventStore, cameras, alerts)
```

**Two systemd services:**
- `trio-cortex.service` — FastAPI API server on port 8000 (nginx → 80)
- `trio-pipeline-truckee.service` — HLS pipeline for one camera

No Docker, no container orchestration. Python venv + systemd + nginx.

## Environment Variables

| Var | Value | Used by |
|-----|-------|---------|
| `TRIO_INFERENCE_URL` | `http://70.69.192.6:11565` | Pipeline → trio-core (YOLO + VLM) |
| `DATABASE_URL` | Neon PG connection string | TrioDB (observations, entities, stream sessions) |
| `LLM_BASE_URL` | `https://gateway.iotex.ai/v1` | Chat, reports, insights, entity extraction |
| `LLM_API_KEY` | IoTeX gateway key | Same |
| `LLM_MODEL` | `gemini-2.5-flash` | Same |
| `VLM_API_BASE` / `VLM_API_KEY` | IoTeX (fallback, unused when trio-core is set) | Pipeline VLM fallback |
| `TRIO_DB_PATH` | `/opt/trio-cortex/data/trio_console.db` | EventStore (SQLite) |
| `TRIO_TOKEN_SECRET` | random hex | Legacy demo auth signing |

## System Boundary

```
┌─────────────────────────────────────────────────────────────┐
│  MAC MINI (70.69.192.6:11565)                               │
│  trio-core: YOLO v10n + Qwen3.5-VL-4B (MPS)                │
│  Owns: object detection, vision-language scene description   │
└──────────────────────┬──────────────────────────────────────┘
                       │ HTTP (detect, describe)
                       │ ~1s YOLO, ~83s VLM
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
│  ├─ YOLO detect → trio-core                                  │
│  ├─ VLM describe → trio-core                                 │
│  ├─ Memory (semantic/episodic/procedural)                    │
│  ├─ Synthesis (anomaly detection, pattern mining)            │
│  └─ Store observations → Neon PG                             │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│  NEON PG (shared database)                                   │
│  ├─ better-auth: user, session, account (frontend owns)      │
│  ├─ cortex: observations, vjepa_vectors, tracked_entities,   │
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
- ML inference (trio-core on Mac Mini)
- Billing/credits (Polar on frontend)
- Frontend rendering

## Known Gaps

- **EventStore** (SQLite) and **TrioDB** (Neon PG) are split — API reads events from SQLite but pipeline writes observations to PG. Needs unification.
- **VLM latency** — ~83s per call over internet to Mac Mini. Acceptable for now, would improve with a colocated inference server.
- **V-JEPA disabled** on droplet (no torch/MPS GPU). Pipeline uses YOLO count changes as VLM trigger instead.

## Deploy Scripts

```bash
# Fresh setup (run as root on Ubuntu 24.04)
bash deploy/setup.sh

# Update code + restart
bash deploy/update.sh

# Or manually:
rsync -az --exclude='.git,.venv,__pycache__,data/' . root@143.110.224.166:/opt/trio-cortex/
ssh root@143.110.224.166 "chown -R trio:trio /opt/trio-cortex && systemctl restart trio-cortex trio-pipeline-truckee"
```

## Useful Commands

```bash
# Service status
systemctl status trio-cortex
systemctl status trio-pipeline-truckee

# Logs
journalctl -u trio-cortex -f
journalctl -u trio-pipeline-truckee -f

# Health check
curl http://143.110.224.166/health

# Resource usage
free -h && df -h / && ps aux --sort=-%mem | head -5
```
