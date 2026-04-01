from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routers.stream import router as stream_router
from cortex.orchestrator import AnalysisBridge, StreamOrchestrator
from cortex.stream.config import StreamSettings
from cortex.stream.manager import StreamManager
from cortex.stream.types import ProviderType


def make_app() -> FastAPI:
    app = FastAPI()
    app.state.stream_settings = StreamSettings()
    app.state.stream_manager = StreamManager(app.state.stream_settings)
    app.state.stream_orchestrator = StreamOrchestrator(
        app.state.stream_manager,
        AnalysisBridge(),
        app.state.stream_settings,
    )
    app.include_router(stream_router)
    return app


def test_post_whip_valid_offer_returns_201(monkeypatch) -> None:
    app = make_app()

    session = app.state.stream_manager.create_session(
        "webrtc://session-1",
        ProviderType.WEBRTC,
        session_id="session-1",
    )

    async def fake_create(self, sdp_offer):
        del sdp_offer
        return session, "answer-sdp"

    monkeypatch.setattr(type(app.state.stream_orchestrator), "create_whip_session", fake_create)

    with TestClient(app) as client:
        response = client.post(
            "/api/stream/whip",
            content="v=0\nm=video 9 UDP/TLS/RTP/SAVPF 96\na=sendrecv\na=rtpmap:96 H264/90000",
            headers={"Content-Type": "application/sdp"},
        )

    assert response.status_code == 201
    assert response.headers["location"].endswith("/api/stream/whip/session-1")
    assert response.headers["etag"] == '"session-1"'


def test_post_whip_invalid_content_type_returns_400() -> None:
    app = make_app()
    with TestClient(app) as client:
        response = client.post("/api/stream/whip", content="offer", headers={"Content-Type": "text/plain"})

    assert response.status_code == 400


def test_get_whip_existing_session_returns_200() -> None:
    app = make_app()
    session = app.state.stream_manager.create_session(
        "webrtc://session-1",
        ProviderType.WEBRTC,
        session_id="session-1",
    )
    with TestClient(app) as client:
        response = client.get(f"/api/stream/whip/{session.session_id}")

    assert response.status_code == 200
    assert response.json()["session_id"] == session.session_id


def test_get_whip_unknown_session_returns_404() -> None:
    app = make_app()
    with TestClient(app) as client:
        response = client.get("/api/stream/whip/missing")

    assert response.status_code == 404


def test_delete_whip_returns_200(monkeypatch) -> None:
    app = make_app()

    async def fake_stop(self, session_id):
        del session_id
        return None

    monkeypatch.setattr(type(app.state.stream_orchestrator), "stop_session", fake_stop)

    with TestClient(app) as client:
        response = client.delete("/api/stream/whip/session-1")

    assert response.status_code == 200


def test_patch_whip_returns_405() -> None:
    app = make_app()
    app.state.stream_manager.create_session(
        "webrtc://session-1",
        ProviderType.WEBRTC,
        session_id="session-1",
    )
    with TestClient(app) as client:
        response = client.patch("/api/stream/whip/session-1")

    assert response.status_code == 405


def test_options_whip_returns_headers() -> None:
    app = make_app()
    with TestClient(app) as client:
        response = client.options("/api/stream/whip")

    assert response.status_code == 200
    assert response.headers["accept-post"] == "application/sdp"
