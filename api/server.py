"""Trio Cortex Application Server — serves all console + inference APIs.

This is the unified application server that combines:
- Console APIs: auth, cameras, events, metrics, alerts, chat, reports, analytics, insights
- Inference APIs: VLM describe, YOLO detect (proxied from trio-core)

Usage:
    python -m api.server
    # or with a specific VLM model:
    TRIO_MODEL=Qwen/Qwen2.5-VL-3B-Instruct-4bit python -m api.server

Runs on port 8000.
"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.store import EventStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("trio.cortex")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize event store on startup, close on shutdown."""
    # DB path: use trio-core's data directory (shared with pipelines)
    db_path = os.environ.get("TRIO_DB_PATH",
        os.path.join(os.path.dirname(__file__), "..", "..", "trio-core", "data", "trio_console.db"))
    store = EventStore(db_path=db_path)
    await store.init()
    app.state.event_store = store
    logger.info("Cortex application server ready — event store loaded")
    yield
    await store.close()


def create_app() -> FastAPI:
    """Create the Trio Cortex FastAPI application."""
    app = FastAPI(
        title="Trio Cortex — Application Server",
        description=(
            "Unified API server for Trio Enterprise. "
            "Serves console APIs (auth, cameras, events, chat, reports) "
            "and inference APIs (VLM, YOLO) from a single process."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    allowed_origins = os.environ.get("CORS_ORIGINS", "http://localhost:3000,http://localhost:3001").split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        allow_credentials=True,
    )

    # ── Register all console routers ──────────────────────────────────────
    from api.routers import (
        alerts,
        analytics,
        auth,
        auto_alerts,
        cameras,
        chat,
        entities,
        events,
        ingest,
        stream,
        insights,
        intelligence,
        metrics,
        report_export,
        reports,
        system_metrics,
    )

    app.include_router(auth.router)
    app.include_router(cameras.router)
    app.include_router(entities.router)
    app.include_router(events.router)
    app.include_router(metrics.router)
    app.include_router(analytics.router)
    app.include_router(insights.router)
    app.include_router(intelligence.router)
    app.include_router(reports.router)
    app.include_router(report_export.router)
    app.include_router(alerts.router)
    app.include_router(auto_alerts.router)
    app.include_router(chat.router)
    app.include_router(system_metrics.router)
    app.include_router(ingest.router)
    app.include_router(stream.router)

    # ── Include trio-core inference router (legacy, optional) ──────────────
    # Only needed when trio-core is installed locally for backward compat.
    try:
        from trio_core.api.routers import inference
        app.include_router(inference.router)
        logger.info("Inference router (trio-core) registered")
    except ImportError:
        logger.warning(
            "trio-core not installed — inference endpoints (/api/inference/*) "
            "will not be available. Install trio-core to enable them."
        )

    # ── Health endpoint ───────────────────────────────────────────────────
    @app.get("/health")
    async def health():
        model = os.environ.get("TRIO_MODEL", "not-configured")
        return {
            "status": "ok",
            "service": "trio-cortex",
            "model": model,
        }

    return app


def main():
    """Run the Cortex application server."""
    # Ensure the project root is on sys.path so `from api.xxx` resolves
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    host = os.environ.get("TRIO_HOST", "0.0.0.0")
    port = int(os.environ.get("TRIO_PORT", "8000"))

    app = create_app()
    logger.info("Starting Trio Cortex on %s:%d", host, port)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
