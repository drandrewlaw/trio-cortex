from __future__ import annotations

from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
import pytest

from api.routers.stream import router as stream_router
from api.server import register_stream_error_handlers
from cortex.orchestrator import AnalysisBridge, StreamOrchestrator
from cortex.stream.config import StreamSettings
from cortex.stream.exceptions import (
    MaxSessionsReached,
    SessionNotFound,
    StreamError,
    StreamResolutionError,
    WHIPNegotiationError,
)
from cortex.stream.manager import StreamManager
from cortex.stream.metrics import reset_stream_metrics_for_tests
import base64
import hashlib
import hmac


class FakeProvider:
    def __init__(self, source_url, media_buffer, settings):
        self.source_url = source_url
        self.media_buffer = media_buffer
        self.settings = settings
        self.started = False
        self.stopped = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True

    def is_connected(self) -> bool:
        return self.started and not self.stopped


class FailingProvider(FakeProvider):
    async def start(self) -> None:
        raise StreamResolutionError("failed to resolve source")


def _metric_value(name: str, labels: dict[str, str]) -> float:
    value = REGISTRY.get_sample_value(name, labels)
    return 0.0 if value is None else float(value)


def make_app(*, stream_max_sessions: int = 10) -> FastAPI:
    app = FastAPI()
    app.state.stream_settings = StreamSettings(stream_max_sessions=stream_max_sessions)
    app.state.stream_manager = StreamManager(app.state.stream_settings)
    app.state.stream_orchestrator = StreamOrchestrator(
        app.state.stream_manager,
        AnalysisBridge(),
        app.state.stream_settings,
    )
    register_stream_error_handlers(app)
    app.include_router(stream_router)

    error_router = APIRouter()

    @error_router.get("/raise/session-not-found")
    async def raise_session_not_found():
        raise SessionNotFound("missing session")

    @error_router.get("/raise/max-sessions")
    async def raise_max_sessions():
        raise MaxSessionsReached("session cap hit")

    @error_router.get("/raise/whip")
    async def raise_whip():
        raise WHIPNegotiationError("bad whip offer")

    @error_router.get("/raise/resolution")
    async def raise_resolution():
        raise StreamResolutionError("upstream resolution failed")

    @error_router.get("/raise/stream")
    async def raise_stream():
        raise StreamError("generic stream failure")

    app.include_router(error_router)
    return app


def _demo_token(username: str = "test", tenant: str = "test", secret: str = "dev-secret") -> str:
    payload = base64.b64encode(f"{username}:{tenant}".encode()).decode()
    sig = hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()[:32]
    return f"{payload}.{sig}"


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {_demo_token()}"}


@pytest.fixture(autouse=True)
def reset_metrics() -> None:
    reset_stream_metrics_for_tests()


def test_stream_health_returns_expected_shape() -> None:
    with TestClient(make_app()) as client:
        response = client.get("/api/stream/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "active_sessions": 0,
        "total_sessions": 0,
        "providers": {},
        "buffer_usage_bytes": 0,
    }


def test_stream_health_reflects_provider_counts_and_buffer_usage(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr("cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider)
    monkeypatch.setattr("cortex.orchestrator.stream_orchestrator.RTSPProvider", FakeProvider)

    with TestClient(app) as client:
        youtube = client.post(
            "/api/stream/sessions",
            json={"source_url": "https://youtube.com/watch?v=abc"},
            headers=_auth_headers(),
        )
        rtsp = client.post(
            "/api/stream/sessions",
            json={"source_url": "rtsp://camera.example/live"},
            headers=_auth_headers(),
        )
        youtube_id = youtube.json()["session_id"]
        rtsp_id = rtsp.json()["session_id"]

        app.state.stream_manager.get_session(youtube_id).media_buffer.append(
            b"frame-youtube",
            captured_at=1.0,
            is_keyframe=True,
        )
        app.state.stream_manager.get_session(rtsp_id).media_buffer.append(
            b"frame-rtsp",
            captured_at=2.0,
            is_keyframe=True,
        )

        response = client.get("/api/stream/health")

    assert response.status_code == 200
    body = response.json()
    assert body["active_sessions"] == 2
    assert body["total_sessions"] == 2
    assert body["providers"] == {
        "youtube": {"active_sessions": 1},
        "rtsp": {"active_sessions": 1},
    }
    assert body["buffer_usage_bytes"] > 0


def test_session_not_found_handler_returns_404() -> None:
    with TestClient(make_app()) as client:
        response = client.get("/raise/session-not-found")

    assert response.status_code == 404
    assert response.json() == {"error": "missing session"}


def test_max_sessions_handler_returns_503() -> None:
    with TestClient(make_app()) as client:
        response = client.get("/raise/max-sessions")

    assert response.status_code == 503
    assert response.json() == {"error": "session cap hit"}


def test_whip_negotiation_handler_returns_400() -> None:
    with TestClient(make_app()) as client:
        response = client.get("/raise/whip")

    assert response.status_code == 400
    assert response.json() == {"error": "bad whip offer"}


def test_stream_resolution_handler_returns_502() -> None:
    with TestClient(make_app()) as client:
        response = client.get("/raise/resolution")

    assert response.status_code == 502
    assert response.json() == {"error": "upstream resolution failed"}


def test_stream_error_handler_returns_500() -> None:
    with TestClient(make_app()) as client:
        response = client.get("/raise/stream")

    assert response.status_code == 500
    assert response.json() == {"error": "generic stream failure"}


def test_metrics_increment_on_session_create_and_close(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr("cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider)

    with TestClient(app) as client:
        created = client.post(
            "/api/stream/sessions",
            json={"source_url": "https://youtube.com/watch?v=abc"},
            headers=_auth_headers(),
        )
        session_id = created.json()["session_id"]
        session = app.state.stream_manager.get_session(session_id)
        session.media_buffer.append(b"frame-bytes", captured_at=1.0, is_keyframe=True)

        assert _metric_value(
            "cortex_stream_sessions_total",
            {"provider_type": "youtube", "outcome": "success"},
        ) == 1.0
        assert _metric_value(
            "cortex_stream_sessions_active",
            {"provider_type": "youtube"},
        ) == 1.0
        assert _metric_value(
            "cortex_stream_frames_received_total",
            {"provider_type": "youtube"},
        ) == 1.0
        assert _metric_value(
            "cortex_stream_buffer_bytes",
            {"session_id": session_id},
        ) > 0.0

        deleted = client.delete(f"/api/stream/sessions/{session_id}", headers=_auth_headers())

    assert deleted.status_code == 204
    assert _metric_value(
        "cortex_stream_sessions_active",
        {"provider_type": "youtube"},
    ) == 0.0
    assert _metric_value(
        "cortex_stream_session_duration_seconds_count",
        {"provider_type": "youtube"},
    ) == 1.0
    assert _metric_value(
        "cortex_stream_buffer_bytes",
        {"session_id": session_id},
    ) == 0.0


def test_failed_session_increments_failed_metrics(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr("cortex.orchestrator.stream_orchestrator.YouTubeProvider", FailingProvider)

    with TestClient(app) as client:
        response = client.post(
            "/api/stream/sessions",
            json={"source_url": "https://youtube.com/watch?v=abc"},
            headers=_auth_headers(),
        )

    assert response.status_code == 502
    assert response.json() == {"error": "failed to resolve source"}
    assert _metric_value(
        "cortex_stream_sessions_total",
        {"provider_type": "youtube", "outcome": "success"},
    ) == 1.0
    assert _metric_value(
        "cortex_stream_sessions_total",
        {"provider_type": "youtube", "outcome": "failed"},
    ) == 1.0
    assert _metric_value(
        "cortex_stream_errors_total",
        {"provider_type": "youtube", "error_type": "session_failed"},
    ) == 1.0
