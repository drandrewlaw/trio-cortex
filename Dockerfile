# ── Stage 1: build dependencies ──────────────────────────────────────────
FROM python:3.11-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

COPY deploy/requirements-server.txt requirements-server.txt
# yoyo-migrations is needed for DB schema but not in the server requirements
RUN pip install --no-cache-dir --prefix=/install \
    -r requirements-server.txt \
    yoyo-migrations psycopg[binary] python-dotenv

# ── Stage 2: runtime ────────────────────────────────────────────────────
FROM python:3.11-slim

# System libraries required at runtime (opencv, Pillow, psycopg, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libpq5 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder
COPY --from=builder /install /usr/local

# Non-root user
RUN groupadd --gid 1000 cortex \
    && useradd --uid 1000 --gid cortex --create-home cortex

WORKDIR /app

# Copy application code
COPY --chown=cortex:cortex . .

USER cortex

EXPOSE 8000

# Health check against the /health endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run DB migrations then start the API server
CMD ["sh", "-c", "python -m yoyo apply --database \"$DATABASE_URL\" --batch && python -m api.server"]
