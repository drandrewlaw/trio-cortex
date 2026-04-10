#!/bin/bash
# Trio Cortex — start/restart on GPU server (Vast.ai)
# Version: 2026-04-02
#
# Usage:
#   bash deploy/start.sh          # start everything (trio-core + cortex + pipelines)
#   bash deploy/start.sh restart  # restart cortex + pipelines only (keeps trio-core warm)
set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WORKSPACE_ROOT=${WORKSPACE_ROOT:-/workspace}
TRIO_CORE_DIR=${TRIO_CORE_DIR:-$WORKSPACE_ROOT/trio-core}
TRIO_CORTEX_DIR=${TRIO_CORTEX_DIR:-$WORKSPACE_ROOT/trio-cortex}
PY=${PYTHON_BIN:-/opt/conda/bin/python3}
GUARD_PYTHON_BIN=${GUARD_PYTHON_BIN:-python3}
VLM_LOG_FILE=${VLM_LOG_FILE:-/tmp/vlm.log}
CORTEX_LOG_FILE=${CORTEX_LOG_FILE:-/tmp/cortex.log}
STARTUP_WAIT_SECONDS=${STARTUP_WAIT_SECONDS:-0}
CORTEX_HEALTH_TIMEOUT_SECONDS=${CORTEX_HEALTH_TIMEOUT_SECONDS:-120}
CORTEX_HEALTH_POLL_SECONDS=${CORTEX_HEALTH_POLL_SECONDS:-1}
CORTEX_HEALTH_REQUEST_TIMEOUT_SECONDS=${CORTEX_HEALTH_REQUEST_TIMEOUT_SECONDS:-1}

cleanup_cortex_runtime() {
    local pid="${1:-}"
    local pattern="api.server"
    local pipeline_pattern="pipeline_unified"
    local deadline=10

    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null || true
    fi

    pkill -f "$pipeline_pattern" 2>/dev/null || true
    pkill -f "$pattern" 2>/dev/null || true

    while [ "$deadline" -gt 0 ]; do
        if ! pgrep -f "$pipeline_pattern" >/dev/null 2>&1 && ! pgrep -f "$pattern" >/dev/null 2>&1; then
            break
        fi
        sleep 1
        deadline=$((deadline - 1))
    done

    if pgrep -f "$pipeline_pattern" >/dev/null 2>&1; then
        pkill -9 -f "$pipeline_pattern" 2>/dev/null || true
    fi
    if pgrep -f "$pattern" >/dev/null 2>&1; then
        pkill -9 -f "$pattern" 2>/dev/null || true
    fi

    wait "$pid" 2>/dev/null || true
}

RESTART_ONLY=false
if [ "${1:-}" = "restart" ]; then
    RESTART_ONLY=true
fi

export PYTHONPATH="$TRIO_CORE_DIR/src:$TRIO_CORTEX_DIR"
if [ -z "$DATABASE_URL" ]; then
    echo "ERROR: DATABASE_URL not set. Pass it via env or .env file."
    exit 1
fi
export DATABASE_URL
export TRIO_INFERENCE_URL=http://localhost:11565
export VLM_API_BASE=http://localhost:11565/v1
export CORS_ORIGINS="*"
export TRIO_MODEL=Qwen/Qwen3-VL-4B-Instruct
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
    pkill -f "trio_core.api.inference_server" 2>/dev/null || true
    pkill -f "uvicorn.*11565" 2>/dev/null || true
    sleep 2

    cd "$TRIO_CORE_DIR"
    nohup $PY -c "from trio_core.api.inference_server import main; main(host='0.0.0.0', port=11565)" > "$VLM_LOG_FILE" 2>&1 &
    echo "Trio-core PID: $!"
fi

# ── Kill old cortex API + its pipelines ─────────────────────────────────
cleanup_cortex_runtime
sleep 3

# ── Install/update Python dependencies ─────────────────────────────────
cd "$TRIO_CORTEX_DIR"
echo "Installing dependencies..."
$PY -m pip install -q -r deploy/requirements-server.txt 2>&1 | tail -5
echo "Dependencies up to date"

nohup $PY -m api.server > "$CORTEX_LOG_FILE" 2>&1 &
CORTEX_PID=$!
echo "Cortex API PID: $CORTEX_PID"

# ── Cloudflare tunnel (named, persistent domain) ───────────────────────
if ! pgrep -f "cloudflared tunnel" > /dev/null 2>&1; then
    echo "Starting Cloudflare tunnel..."
    pkill -f cloudflared 2>/dev/null || true
    sleep 1
    nohup cloudflared tunnel --protocol http2 --loglevel debug run trio > /tmp/cf_named_tunnel.log 2>&1 &
    echo "CF tunnel PID: $!"
else
    echo "Cloudflare tunnel already running"
fi

# ── Wait and verify ─────────────────────────────────────────────────────
echo "Waiting for startup..."
sleep "$STARTUP_WAIT_SECONDS"

echo "=== VLM ==="
curl -sf http://127.0.0.1:11565/health 2>/dev/null || echo "Still loading (model takes ~30s)"
echo ""
echo "=== Cortex ==="
if ! "$GUARD_PYTHON_BIN" "$SCRIPT_DIR/startup_guard.py" \
    --pid "$CORTEX_PID" \
    --url http://127.0.0.1:8000/health \
    --service-name Cortex \
    --log-file "$CORTEX_LOG_FILE" \
    --timeout-seconds "$CORTEX_HEALTH_TIMEOUT_SECONDS" \
    --poll-interval-seconds "$CORTEX_HEALTH_POLL_SECONDS" \
    --request-timeout-seconds "$CORTEX_HEALTH_REQUEST_TIMEOUT_SECONDS"; then
    cleanup_cortex_runtime "$CORTEX_PID"
    exit 1
fi
echo ""
echo "=== Camera Owners ==="
if ! curl -sf http://127.0.0.1:8000/api/stream/health 2>/dev/null | python3 -c "import sys,json; d=json.load(sys.stdin); print(f'Active sessions: {d.get(\"active_sessions\", 0)} / Total sessions: {d.get(\"total_sessions\", 0)}')"; then
    echo "Could not query stream health"
    exit 1
fi
echo ""
echo "=== Tunnel ==="
curl -sf https://trio-relay.machinefi.com/health 2>/dev/null || echo "Tunnel not ready yet"
