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

import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Load .env from repo root (local dev); production uses /etc/trio-cortex.env via systemd
_env_file = Path(__file__).resolve().parent.parent / ".env"
if _env_file.exists():
    from dotenv import load_dotenv

    load_dotenv(_env_file)

import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from fastapi import Request  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

from api.store import EventStore  # noqa: E402
from cortex.stream.exceptions import (  # noqa: E402
    MaxSessionsReached,
    SessionNotFound,
    StreamError,
    StreamResolutionError,
    WHIPNegotiationError,
)

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("trio.cortex")


async def _run_camera_autostart(app: FastAPI, store: EventStore) -> None:
    orchestrator = getattr(app.state, "stream_orchestrator", None)
    if orchestrator is None:
        return

    try:
        cameras = await store.list_cameras()
        started = await orchestrator.autostart_enabled_cameras(cameras)
        if started:
            logger.info(
                "Auto-started %d autonomous camera pipeline(s) on server boot",
                started,
            )
    except asyncio.CancelledError:
        logger.info("Camera auto-start task cancelled during shutdown")
        raise
    except Exception:
        logger.warning("Pipeline auto-start failed", exc_info=True)


def register_stream_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(SessionNotFound)
    async def session_not_found_handler(
        request: Request, exc: SessionNotFound
    ) -> JSONResponse:
        del request
        return JSONResponse(status_code=404, content={"error": str(exc)})

    @app.exception_handler(MaxSessionsReached)
    async def max_sessions_handler(
        request: Request, exc: MaxSessionsReached
    ) -> JSONResponse:
        del request
        return JSONResponse(status_code=503, content={"error": str(exc)})

    @app.exception_handler(WHIPNegotiationError)
    async def whip_error_handler(
        request: Request, exc: WHIPNegotiationError
    ) -> JSONResponse:
        del request
        return JSONResponse(status_code=400, content={"error": str(exc)})

    @app.exception_handler(StreamResolutionError)
    async def resolution_error_handler(
        request: Request, exc: StreamResolutionError
    ) -> JSONResponse:
        del request
        return JSONResponse(status_code=502, content={"error": str(exc)})

    @app.exception_handler(StreamError)
    async def stream_error_handler(request: Request, exc: StreamError) -> JSONResponse:
        del request
        return JSONResponse(status_code=500, content={"error": str(exc)})


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize event store and stream subsystem on startup."""
    store = EventStore()
    await store.init()
    app.state.event_store = store

    # ── Shared inference runtime ────────────────────────────────────────
    try:
        from cortex.inference import (
            get_inference_runtime,
            warm_global_inference_runtime,
        )

        app.state.inference_runtime = get_inference_runtime()
        warm_global_inference_runtime()
        logger.info("Shared inference runtime initialized")
    except Exception:
        logger.warning("Shared inference runtime failed to initialize", exc_info=True)

    # ── Stream subsystem ─────────────────────────────────────────────────
    try:
        from cortex.db import TrioDB
        from cortex.stream.config import StreamSettings
        from cortex.stream.manager import StreamManager
        from cortex.orchestrator.analysis_bridge import AnalysisBridge
        from cortex.orchestrator.stream_orchestrator import StreamOrchestrator

        stream_settings = StreamSettings()
        trio_db = TrioDB()
        stream_manager = StreamManager(stream_settings, db=trio_db)
        bridge = AnalysisBridge()
        orchestrator = StreamOrchestrator(stream_manager, bridge, stream_settings)

        app.state.stream_settings = stream_settings
        app.state.stream_manager = stream_manager
        app.state.stream_orchestrator = orchestrator
        app.state.trio_db = trio_db

        await orchestrator.startup()
        logger.info("Stream subsystem initialized")
    except Exception:
        logger.warning("Stream subsystem failed to initialize", exc_info=True)

    # ── Register enabled camera owners through orchestrator ──────────────
    if hasattr(app.state, "stream_orchestrator"):
        app.state.autostart_task = asyncio.create_task(
            _run_camera_autostart(app, store)
        )

    logger.info("Cortex application server ready — event store loaded")
    yield

    # ── Shutdown ─────────────────────────────────────────────────────────
    autostart_task = getattr(app.state, "autostart_task", None)
    if autostart_task is not None and not autostart_task.done():
        autostart_task.cancel()
        try:
            await autostart_task
        except asyncio.CancelledError:
            pass

    if hasattr(app.state, "stream_orchestrator"):
        try:
            await app.state.stream_orchestrator.shutdown()
            await app.state.stream_manager.flush_persistence()
        except Exception:
            logger.warning("Stream shutdown error", exc_info=True)
    if hasattr(app.state, "trio_db"):
        try:
            app.state.trio_db.close()
        except Exception:
            pass
    await store.close()


def create_app() -> FastAPI:
    """Create the Trio Cortex FastAPI application."""
    app = FastAPI(
        title="Trio Cortex — Application Server",
        description=(
            "Unified API server for Trio Enterprise. "
            "Serves console APIs (auth, cameras, events, chat, reports, intelligence, stream). "
            "analytics, alerts, and stream session management."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    allowed_origins = os.environ.get(
        "CORS_ORIGINS", "http://localhost:3000,http://localhost:3001"
    ).split(",")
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
    app.include_router(stream.router)

    register_stream_error_handlers(app)

    # ── Health endpoint ───────────────────────────────────────────────────
    @app.get("/health")
    async def health():
        inference_runtime = getattr(app.state, "inference_runtime", None)
        inference = None
        if inference_runtime:
            from dataclasses import asdict

            inference = asdict(inference_runtime.status())
        return {
            "status": "ok",
            "service": "trio-cortex",
            "model": os.environ.get("TRIO_MODEL", "not-configured"),
            "inference": inference,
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
