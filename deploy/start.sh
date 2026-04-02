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
export DATABASE_URL="${DATABASE_URL:-postgresql://neondb_owner:npg_QYL9swxob4UC@ep-old-grass-amvg92zc-pooler.c-5.us-east-1.aws.neon.tech/neondb?sslmode=require}"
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
