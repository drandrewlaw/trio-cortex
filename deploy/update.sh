#!/usr/bin/env bash
# Quick update — pull latest code and restart service
set -euo pipefail

APP_DIR="/opt/trio-cortex"

cd "$APP_DIR"
sudo -u trio git pull origin main
sudo -u trio .venv/bin/pip install -q -r deploy/requirements-server.txt
sudo systemctl restart trio-cortex

echo "Updated and restarted. Check: sudo systemctl status trio-cortex"
