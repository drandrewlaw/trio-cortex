#!/usr/bin/env bash
# Trio Cortex — DigitalOcean droplet setup (Ubuntu 24.04, no Docker)
set -euo pipefail

APP_USER="trio"
APP_DIR="/opt/trio-cortex"
REPO_URL="https://github.com/machinefi/trio-cortex.git"
BRANCH="main"

echo "=== Trio Cortex server setup ==="

# System packages
apt-get update -qq
apt-get install -y -qq python3.12 python3.12-venv python3-pip ffmpeg nginx certbot python3-certbot-nginx git curl

# Create app user
if ! id "$APP_USER" &>/dev/null; then
    useradd -r -m -s /bin/bash "$APP_USER"
fi

# Clone or pull repo
if [ -d "$APP_DIR" ]; then
    cd "$APP_DIR" && git pull origin "$BRANCH"
else
    git clone -b "$BRANCH" "$REPO_URL" "$APP_DIR"
fi
chown -R "$APP_USER:$APP_USER" "$APP_DIR"

# Python venv + deps
su - "$APP_USER" -c "
    cd $APP_DIR
    python3.12 -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -r deploy/requirements-server.txt
"

# Data directories
mkdir -p "$APP_DIR/data/frames"
chown -R "$APP_USER:$APP_USER" "$APP_DIR/data"

# Environment file
if [ ! -f /etc/trio-cortex.env ]; then
    TOKEN_SECRET=$(python3 -c "import secrets; print(secrets.token_hex(32))")
    cat > /etc/trio-cortex.env <<ENVEOF
TRIO_HOST=0.0.0.0
TRIO_PORT=8000
TRIO_DB_PATH=/opt/trio-cortex/data/trio_console.db
TRIO_TOKEN_SECRET=${TOKEN_SECRET}
CORS_ORIGINS=*

# PostgreSQL (Neon) — required for production
DATABASE_URL=

# LLM (IoTeX AI Gateway or any OpenAI-compatible)
LLM_BASE_URL=https://gateway.iotex.ai/v1
LLM_API_KEY=
LLM_MODEL=gemini-2.5-flash

# VLM (vision inference — OpenAI-compatible endpoint)
VLM_API_BASE=
VLM_API_KEY=
VLM_MODEL=

# Trio-core (local YOLO+VLM inference, optional)
TRIO_INFERENCE_URL=
ENVEOF
    chmod 600 /etc/trio-cortex.env
    echo ">>> Edit /etc/trio-cortex.env to fill in secrets (DATABASE_URL, LLM_API_KEY, VLM_*)"
fi

# Systemd service
cat > /etc/systemd/system/trio-cortex.service <<'UNITEOF'
[Unit]
Description=Trio Cortex API Server
After=network.target

[Service]
Type=simple
User=trio
WorkingDirectory=/opt/trio-cortex
EnvironmentFile=/etc/trio-cortex.env
ExecStart=/opt/trio-cortex/.venv/bin/python -m api.server
Restart=always
RestartSec=5
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
UNITEOF

systemctl daemon-reload
systemctl enable trio-cortex
systemctl restart trio-cortex

# Nginx reverse proxy
cat > /etc/nginx/sites-available/trio-cortex <<'NGXEOF'
server {
    listen 80;
    server_name _;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 300s;
        proxy_connect_timeout 10s;
    }
}
NGXEOF

ln -sf /etc/nginx/sites-available/trio-cortex /etc/nginx/sites-enabled/trio-cortex
rm -f /etc/nginx/sites-enabled/default
nginx -t && systemctl reload nginx

echo "=== Setup complete ==="
echo "Service status: systemctl status trio-cortex"
echo "Logs: journalctl -u trio-cortex -f"
