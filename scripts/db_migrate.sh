#!/usr/bin/env bash
# Run yoyo migrations using DATABASE_URL from environment or .env file.
#
# Usage:
#   ./scripts/db_migrate.sh          # apply pending migrations
#   ./scripts/db_migrate.sh rollback # rollback last migration

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# Activate .venv if present
if [ -f "$PROJECT_DIR/.venv/bin/activate" ]; then
  source "$PROJECT_DIR/.venv/bin/activate"
fi

# Load DATABASE_URL from .env if not already set
if [ -z "${DATABASE_URL:-}" ] && [ -f .env ]; then
  DATABASE_URL="$(grep '^DATABASE_URL=' .env | cut -d= -f2- | tr -d '"' | tr -d "'")"
  export DATABASE_URL
fi

if [ -z "${DATABASE_URL:-}" ]; then
  echo "ERROR: DATABASE_URL is not set." >&2
  echo "  export DATABASE_URL=postgresql://user:pass@host:5432/dbname" >&2
  exit 1
fi

# Build yoyo-compatible URL:
# 1. Change scheme from postgresql:// to postgresql+psycopg://
# 2. Strip channel_binding param (not supported by yoyo)
YOYO_URL="$(echo "$DATABASE_URL" | sed 's|^postgresql://|postgresql+psycopg://|' | sed 's|[&?]channel_binding=[^&]*||g')"

ACTION="${1:-apply}"

exec yoyo "$ACTION" --batch --database "$YOYO_URL"
