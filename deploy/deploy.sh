#!/usr/bin/env bash
# Deploy trio-cortex to the DigitalOcean droplet.
#
# Usage:
#   bash deploy/deploy.sh              # deploy + restart API only
#   bash deploy/deploy.sh --all        # deploy + restart API + pipeline
#   bash deploy/deploy.sh --deps       # deploy + install deps + restart
#
# Prerequisites:
#   - SSH access to root@143.110.224.166 (via ssh key)
#   - Run from the repo root directory
#
# First-time setup:
#   1. Provision droplet: bash deploy/setup.sh (run ON the droplet as root)
#   2. Edit /etc/trio-cortex.env on the droplet with secrets
#   3. Run this script to deploy code

set -euo pipefail

HOST="root@143.110.224.166"
REMOTE_DIR="/opt/trio-cortex"
EXCLUDES="--exclude=.git --exclude=__pycache__ --exclude=.venv --exclude=*.pyc --exclude=data/ --exclude=memory_store/ --exclude=results/ --exclude=.env"

# Parse flags
INSTALL_DEPS=false
RESTART_PIPELINE=false
for arg in "$@"; do
    case $arg in
        --deps) INSTALL_DEPS=true ;;
        --all)  RESTART_PIPELINE=true ;;
    esac
done

echo "=== Deploying trio-cortex to $HOST ==="

# 1. Upload code
echo "Uploading code..."
rsync -az $EXCLUDES -e ssh . "$HOST:$REMOTE_DIR/"
ssh "$HOST" "chown -R trio:trio $REMOTE_DIR"
echo "Code uploaded."

# 2. Install deps (optional)
if $INSTALL_DEPS; then
    echo "Installing dependencies..."
    ssh "$HOST" "su - trio -c '$REMOTE_DIR/.venv/bin/pip install -q -r $REMOTE_DIR/deploy/requirements-server.txt'"
    echo "Dependencies installed."
fi

# 3. Restart API server
echo "Restarting trio-cortex API..."
ssh "$HOST" "systemctl restart trio-cortex"

# 4. Restart pipeline (optional)
if $RESTART_PIPELINE; then
    echo "Restarting pipeline..."
    ssh "$HOST" "systemctl restart trio-pipeline-truckee"
fi

# 5. Health check
sleep 3
STATUS=$(ssh "$HOST" "curl -s http://127.0.0.1:8000/health" 2>/dev/null || echo "FAIL")
echo "Health: $STATUS"
echo "=== Done ==="
