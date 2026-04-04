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
from pathlib import Path

# Load .env from repo root (local dev); production uses /etc/trio-cortex.env via systemd
_env_file = Path(__file__).resolve().parent.parent / ".env"
if _env_file.exists():
    from dotenv import load_dotenv

    load_dotenv(_env_file)

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from fastapi import Request
from fastapi.responses import JSONResponse

from api.store import EventStore
from cortex.stream.exceptions import (
    MaxSessionsReached,
    SessionNotFound,
    StreamError,
    StreamResolutionError,
    WHIPNegotiationError,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("trio.cortex")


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

    # ── Auto-start pipelines for all enabled cameras ─────────────────────
    try:
        import subprocess
        import re as _re

        cameras = await store.list_cameras()
        started = 0
        for cam in cameras:
            if not cam.get("enabled", True) or not cam.get("source_url"):
                continue

            cam_id = cam["id"]
            cam_name = cam.get("name", cam_id)
            source_url = cam["source_url"]
            safe_id = _re.sub(r"[^a-zA-Z0-9_-]", "_", cam_id)

            # Detect source type from URL
            if source_url.startswith("earthcam://"):
                earthcam_key = source_url.replace("earthcam://", "")
                cmd = [
                    sys.executable,
                    "pipeline_unified.py",
                    "--source",
                    "earthcam",
                    "--earthcam-id",
                    earthcam_key,
                    "--camera-id",
                    cam_id,
                    "--camera-name",
                    cam_name,
                    "--hours",
                    "24",
                ]
            elif "youtube.com" in source_url or "youtu.be" in source_url:
                cmd = [
                    sys.executable,
                    "pipeline_unified.py",
                    "--source",
                    "youtube",
                    "--youtube-url",
                    source_url,
                    "--camera-id",
                    cam_id,
                    "--camera-name",
                    cam_name,
                    "--hours",
                    "24",
                ]
            elif source_url.endswith(".m3u8") or source_url.startswith("http"):
                cmd = [
                    sys.executable,
                    "pipeline_unified.py",
                    "--source",
                    "hls",
                    "--hls-url",
                    source_url,
                    "--camera-id",
                    cam_id,
                    "--camera-name",
                    cam_name,
                    "--hours",
                    "24",
                ]
            elif source_url.startswith("rtsp://"):
                cmd = [
                    sys.executable,
                    "pipeline_unified.py",
                    "--source",
                    "rtsp",
                    "--rtsp-url",
                    source_url,
                    "--camera-id",
                    cam_id,
                    "--camera-name",
                    cam_name,
                    "--hours",
                    "24",
                ]
            else:
                logger.warning(
                    "Unknown source type for %s: %s", cam_id, source_url[:50]
                )
                continue

            log_file = f"/tmp/trio_pipe_{safe_id}.log"
            with open(log_file, "w") as log_f:
                proc = subprocess.Popen(
                    cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True
                )
            logger.info(
                "Started pipeline for %s [%s] (PID %d, log: %s)",
                cam_id,
                source_url[:30],
                proc.pid,
                log_file,
            )
            started += 1

        if started:
            logger.info("Auto-started %d pipeline(s) on server boot", started)
    except Exception:
        logger.warning("Pipeline auto-start failed", exc_info=True)

    logger.info("Cortex application server ready — event store loaded")
    yield

    # ── Shutdown ─────────────────────────────────────────────────────────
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
