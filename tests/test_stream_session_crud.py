from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routers.stream import router as stream_router
from api.server import register_stream_error_handlers
from cortex.orchestrator import AnalysisBridge, StreamOrchestrator
from cortex.stream.config import StreamSettings
from cortex.stream.manager import StreamManager
import base64
import hashlib
import hmac


def make_app() -> FastAPI:
    app = FastAPI()
    app.state.stream_settings = StreamSettings()
    app.state.stream_manager = StreamManager(app.state.stream_settings)
    app.state.stream_orchestrator = StreamOrchestrator(
        app.state.stream_manager,
        AnalysisBridge(),
        app.state.stream_settings,
    )
    register_stream_error_handlers(app)
    app.include_router(stream_router)
    return app


def _demo_token(username: str = "test", tenant: str = "test", secret: str = "dev-secret") -> str:
    payload = base64.b64encode(f"{username}:{tenant}".encode()).decode()
    sig = hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()[:32]
    return f"{payload}.{sig}"


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {_demo_token()}"}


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


def test_post_sessions_with_youtube_url_returns_201(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr("cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider)

    with TestClient(app) as client:
        response = client.post(
            "/api/stream/sessions",
            json={"source_url": "https://youtube.com/watch?v=abc"},
            headers=_auth_headers(),
        )

    assert response.status_code == 201
    assert response.json()["provider_type"] == "youtube"
    assert response.json()["state"] == "active"


def test_get_sessions_lists_sessions(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr("cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider)
    with TestClient(app) as client:
        client.post("/api/stream/sessions", json={"source_url": "https://youtube.com/watch?v=abc"}, headers=_auth_headers())
        response = client.get("/api/stream/sessions", headers=_auth_headers())

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_get_session_detail(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr("cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider)
    with TestClient(app) as client:
        created = client.post("/api/stream/sessions", json={"source_url": "https://youtube.com/watch?v=abc"}, headers=_auth_headers()).json()
        response = client.get(f"/api/stream/sessions/{created['session_id']}", headers=_auth_headers())

    assert response.status_code == 200
    assert response.json()["session_id"] == created["session_id"]


def test_delete_session_returns_204(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr("cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider)
    with TestClient(app) as client:
        created = client.post("/api/stream/sessions", json={"source_url": "https://youtube.com/watch?v=abc"}, headers=_auth_headers()).json()
        response = client.delete(f"/api/stream/sessions/{created['session_id']}", headers=_auth_headers())
        status = client.get(f"/api/stream/sessions/{created['session_id']}", headers=_auth_headers())

    assert response.status_code == 204
    assert status.status_code == 200
    assert status.json()["state"] == "closed"


def test_post_sessions_with_unsupported_url_returns_error() -> None:
    app = make_app()
    with TestClient(app) as client:
        response = client.post("/api/stream/sessions", json={"source_url": "https://example.com/video.mp4"}, headers=_auth_headers())

    assert response.status_code == 502


def test_auto_detect_provider_type_from_url(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr("cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider)
    with TestClient(app) as client:
        response = client.post("/api/stream/sessions", json={"source_url": "https://youtu.be/abc"}, headers=_auth_headers())

    assert response.status_code == 201
    assert response.json()["provider_type"] == "youtube"


def test_post_sessions_with_rtsp_url_returns_201(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr("cortex.orchestrator.stream_orchestrator.RTSPProvider", FakeProvider)

    with TestClient(app) as client:
        response = client.post(
            "/api/stream/sessions",
            json={"source_url": "rtsp://camera.example/live"},
            headers=_auth_headers(),
        )

    assert response.status_code == 201
    assert response.json()["provider_type"] == "rtsp"


def test_attach_and_detach_analysis_endpoints(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr("cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider)

    async def fake_attach(self, session_id: str, camera_id: str | None = None) -> str:
        del camera_id
        return session_id

    async def fake_detach(self, session_id: str) -> None:
        del session_id
        return None

    monkeypatch.setattr(type(app.state.stream_orchestrator), "attach_analysis", fake_attach)
    monkeypatch.setattr(type(app.state.stream_orchestrator), "detach_analysis", fake_detach)

    with TestClient(app) as client:
        created = client.post("/api/stream/sessions", json={"source_url": "https://youtube.com/watch?v=abc"}, headers=_auth_headers()).json()
        attach = client.post(f"/api/stream/sessions/{created['session_id']}/analyze", json={"camera_id": "cam1"}, headers=_auth_headers())
        detach = client.delete(f"/api/stream/sessions/{created['session_id']}/analyze", headers=_auth_headers())

    assert attach.status_code == 200
    assert attach.json()["attached"] is True
    assert detach.status_code == 200
    assert detach.json()["detached"] is True


def test_stream_sessions_reject_missing_auth(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr("cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider)

    with TestClient(app) as client:
        response = client.post("/api/stream/sessions", json={"source_url": "https://youtube.com/watch?v=abc"})

    assert response.status_code == 401


def test_stream_sessions_accept_api_key_auth(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr("cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider)
    monkeypatch.setattr(
        "api.routers.auth._lookup_api_key",
        lambda raw_key: {"id": "ak_test", "user_id": "user-1", "tenant": "test", "enabled": True},
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/stream/sessions",
            json={"source_url": "https://youtube.com/watch?v=abc"},
            headers={"X-API-Key": "trio_test_key"},
        )

    assert response.status_code == 201
