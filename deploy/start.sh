#!/bin/bash
# Trio Cortex — start/restart on GPU server (Vast.ai)
# Version: 2026-04-02
#
# Usage:
#   bash deploy/start.sh          # start everything (trio-core + cortex + pipelines)
#   bash deploy/start.sh restart  # restart cortex + pipelines only (keeps trio-core warm)
set -e

RESTART_ONLY=false
if [ "${1:-}" = "restart" ]; then
    RESTART_ONLY=true
fi

export PYTHONPATH=/workspace/trio-core/src:/workspace/trio-cortex
if [ -z "$DATABASE_URL" ]; then
    echo "ERROR: DATABASE_URL not set. Pass it via env or .env file."
    exit 1
fi
export DATABASE_URL
export VLM_API_BASE=http://localhost:11565/v1
export VLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct
export CORS_ORIGINS="*"
export TRIO_MODEL=Qwen/Qwen2.5-VL-7B-Instruct

PY=/opt/conda/bin/python3

# ── Trio-core (VLM + YOLO server) ──────────────────────────────────────
if $RESTART_ONLY; then
    # Check if trio-core is alive
    if curl -sf http://127.0.0.1:11565/health > /dev/null 2>&1; then
        echo "Trio-core already running, keeping warm"
    else
        echo "Trio-core not running, starting..."
        RESTART_ONLY=false
    fi
fi

if ! $RESTART_ONLY; then
    pkill -f "trio_core.api.server" 2>/dev/null || true
    pkill -f "uvicorn.*11565" 2>/dev/null || true
    sleep 2

    cd /workspace/trio-core
    nohup $PY -c "
from trio_core.api.server import create_app
import uvicorn
uvicorn.run(create_app(), host='0.0.0.0', port=11565)
" > /tmp/vlm.log 2>&1 &
    echo "Trio-core PID: $!"
fi

# ── Kill old cortex API + its pipelines ─────────────────────────────────
pkill -f "pipeline_unified" 2>/dev/null || true
pkill -f "python3 -m api.server" 2>/dev/null || true
sleep 3

cd /workspace/trio-cortex
nohup $PY -m api.server > /tmp/cortex.log 2>&1 &
echo "Cortex API PID: $!"

# ── Cloudflare tunnel (named, persistent domain) ───────────────────────
if ! pgrep -f "cloudflared tunnel.*run trio" > /dev/null 2>&1; then
    echo "Starting Cloudflare tunnel..."
    pkill -f cloudflared 2>/dev/null || true
    sleep 1
    nohup cloudflared tunnel --protocol http2 run trio > /tmp/cf_named_tunnel.log 2>&1 &
    echo "CF tunnel PID: $!"
else
    echo "Cloudflare tunnel already running"
fi

# ── Wait and verify ─────────────────────────────────────────────────────
echo "Waiting for startup..."
sleep 15

echo "=== VLM ==="
curl -sf http://127.0.0.1:11565/health 2>/dev/null || echo "Still loading (model takes ~30s)"
echo ""
echo "=== Cortex ==="
curl -sf http://127.0.0.1:8000/health 2>/dev/null || echo "Still loading"
echo ""
echo "=== Pipelines ==="
ps aux | grep pipeline_unified | grep -v grep | wc -l | xargs echo "Running:"
echo ""
echo "=== Tunnel ==="
curl -sf https://trio-relay.machinefi.com/health 2>/dev/null || echo "Tunnel not ready yet"
