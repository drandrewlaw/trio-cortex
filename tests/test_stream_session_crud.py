from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routers.stream import router as stream_router
from api.server import register_stream_error_handlers
from cortex.orchestrator import AnalysisBridge, StreamOrchestrator
from cortex.stream.config import StreamSettings
from cortex.stream.manager import StreamManager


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
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/stream/sessions",
            json={"source_url": "https://youtube.com/watch?v=abc"},
        )

    assert response.status_code == 201
    assert response.json()["provider_type"] == "youtube"
    assert response.json()["state"] == "active"


def test_get_sessions_lists_sessions(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )
    with TestClient(app) as client:
        client.post(
            "/api/stream/sessions",
            json={"source_url": "https://youtube.com/watch?v=abc"},
        )
        response = client.get("/api/stream/sessions")

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_get_session_detail(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )
    with TestClient(app) as client:
        created = client.post(
            "/api/stream/sessions",
            json={"source_url": "https://youtube.com/watch?v=abc"},
        ).json()
        response = client.get(f"/api/stream/sessions/{created['session_id']}")

    assert response.status_code == 200
    assert response.json()["session_id"] == created["session_id"]


def test_delete_session_returns_204(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )
    with TestClient(app) as client:
        created = client.post(
            "/api/stream/sessions",
            json={"source_url": "https://youtube.com/watch?v=abc"},
        ).json()
        response = client.delete(f"/api/stream/sessions/{created['session_id']}")
        status = client.get(f"/api/stream/sessions/{created['session_id']}")

    assert response.status_code == 204
    assert status.status_code == 200
    assert status.json()["state"] == "closed"


def test_post_sessions_with_unsupported_url_returns_error() -> None:
    app = make_app()
    with TestClient(app) as client:
        response = client.post(
            "/api/stream/sessions",
            json={"source_url": "ftp://example.com/video.mp4"},
        )

    assert response.status_code == 502


def test_auto_detect_provider_type_from_url(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/stream/sessions", json={"source_url": "https://youtu.be/abc"}
        )

    assert response.status_code == 201
    assert response.json()["provider_type"] == "youtube"


def test_post_sessions_with_rtsp_url_returns_201(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.RTSPProvider", FakeProvider
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/stream/sessions",
            json={"source_url": "rtsp://camera.example/live"},
        )

    assert response.status_code == 201
    assert response.json()["provider_type"] == "rtsp"


def test_attach_and_detach_analysis_endpoints(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    async def fake_attach(self, session_id: str, camera_id: str | None = None) -> str:
        del camera_id
        return session_id

    async def fake_detach(self, session_id: str) -> None:
        del session_id
        return None

    monkeypatch.setattr(
        type(app.state.stream_orchestrator), "attach_analysis", fake_attach
    )
    monkeypatch.setattr(
        type(app.state.stream_orchestrator), "detach_analysis", fake_detach
    )

    with TestClient(app) as client:
        created = client.post(
            "/api/stream/sessions",
            json={"source_url": "https://youtube.com/watch?v=abc"},
        ).json()
        attach = client.post(
            f"/api/stream/sessions/{created['session_id']}/analyze",
            json={"camera_id": "cam1"},
        )
        detach = client.delete(f"/api/stream/sessions/{created['session_id']}/analyze")

    assert attach.status_code == 200
    assert attach.json()["attached"] is True
    assert detach.status_code == 200
    assert detach.json()["detached"] is True


def test_stream_sessions_reject_missing_auth(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )
    monkeypatch.setattr("api.routers.auth._AUTH_DB_URL", "postgresql://fake")
    monkeypatch.setattr("api.routers.auth._lookup_session", lambda token: None)

    with TestClient(app) as client:
        response = client.post(
            "/api/stream/sessions",
            json={"source_url": "https://youtube.com/watch?v=abc"},
        )

    assert response.status_code == 401


def test_stream_sessions_accept_api_key_auth(monkeypatch) -> None:
    app = make_app()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )
    monkeypatch.setattr(
        "api.routers.auth._lookup_api_key",
        lambda raw_key: {
            "id": "ak_test",
            "user_id": "user-1",
            "tenant": "test",
            "enabled": True,
        },
    )
    monkeypatch.setattr(
        "api.routers.auth._AUTH_DB_URL", "postgresql://fake", raising=False
    )
    monkeypatch.setattr("api.routers.auth._lookup_session", lambda token: None)

    with TestClient(app) as client:
        response = client.post(
            "/api/stream/sessions",
            json={"source_url": "https://youtube.com/watch?v=abc"},
            headers={"X-API-Key": "trio_test_key"},
        )

    assert response.status_code == 201
