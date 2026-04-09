from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from api.routers.stream import router as stream_router
from cortex.stream.exceptions import CameraIngestConflict


class FakeStore:
    def __init__(self, cameras=None):
        self._cameras = cameras or [{"id": "cam-1", "name": "Front Door"}]

    async def list_cameras(self):
        return list(self._cameras)


class FakeOrchestrator:
    def __init__(self):
        self.calls = []
        self.raise_conflict = False

    async def ingest_http_mpegts(self, camera_id: str, request):
        if self.raise_conflict:
            raise CameraIngestConflict(
                f"Camera {camera_id} already has an active ingest"
            )
        body = bytearray()
        async for chunk in request.stream():
            if chunk:
                body.extend(chunk)
        self.calls.append((camera_id, bytes(body)))


def make_app(cameras=None) -> FastAPI:
    app = FastAPI()
    app.state.event_store = FakeStore(cameras)
    app.state.stream_orchestrator = FakeOrchestrator()
    app.include_router(stream_router)
    return app


async def _allowed_camera_ids(request, store):
    del request, store
    return ["cam-1"]


async def _forbidden_camera_ids(request, store):
    del request, store
    return ["cam-9"]


def test_post_ingest_requires_auth(monkeypatch) -> None:
    monkeypatch.setattr(
        "api.routers.stream.require_api_key_auth",
        lambda authorization, x_api_key: (_ for _ in ()).throw(Exception("bad auth")),
        raising=False,
    )
    monkeypatch.setattr(
        "api.routers.stream.get_tenant_camera_ids",
        _allowed_camera_ids,
        raising=False,
    )
    with TestClient(make_app()) as client:
        response = client.post(
            "/api/stream/ingest/cam-1",
            content=b"ts",
            headers={"Content-Type": "video/mp2t"},
        )
    assert response.status_code == 401


def test_post_ingest_rejects_bearer_auth(monkeypatch) -> None:
    monkeypatch.setattr("api.routers.auth._AUTH_DB_URL", "postgresql://fake")
    monkeypatch.setattr(
        "api.routers.stream.get_tenant_camera_ids",
        _allowed_camera_ids,
        raising=False,
    )
    with TestClient(make_app()) as client:
        response = client.post(
            "/api/stream/ingest/cam-1",
            content=b"ts",
            headers={
                "Authorization": "Bearer any-token",
                "Content-Type": "video/mp2t",
            },
        )

    assert response.status_code == 401


def test_post_ingest_accepts_demo_token_when_pg_session_lookup_blows_up(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "api.routers.auth.require_api_key_auth",
        lambda authorization, x_api_key: {"tenant": "test"},
        raising=False,
    )
    monkeypatch.setattr(
        "api.routers.auth.get_tenant_from_request",
        lambda request: "test",
        raising=False,
    )
    app = make_app(cameras=[{"id": "cam-1", "name": "Test Camera", "tenant": "test"}])

    with TestClient(app) as client:
        response = client.post(
            "/api/stream/ingest/cam-1",
            content=b"\x47" * 188,
            headers={
                "X-API-Key": "trio_test_key",
                "Content-Type": "video/mp2t",
            },
        )

    assert response.status_code == 204
    assert app.state.stream_orchestrator.calls == [("cam-1", b"\x47" * 188)]


def test_post_ingest_allows_camera_owned_by_demo_tenant_without_name_keyword_match(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "api.routers.auth.require_api_key_auth",
        lambda authorization, x_api_key: {"tenant": "test"},
        raising=False,
    )
    monkeypatch.setattr(
        "api.routers.auth.get_tenant_from_request",
        lambda request: "test",
        raising=False,
    )
    app = make_app(
        cameras=[{"id": "cam-1", "name": "Los Angeles Streets", "tenant": "test"}]
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/stream/ingest/cam-1",
            content=b"\x47" * 188,
            headers={
                "X-API-Key": "trio_test_key",
                "Content-Type": "video/mp2t",
            },
        )

    assert response.status_code == 204
    assert app.state.stream_orchestrator.calls == [("cam-1", b"\x47" * 188)]


def test_post_ingest_rejects_wrong_content_type(monkeypatch) -> None:
    monkeypatch.setattr(
        "api.routers.stream.require_api_key_auth",
        lambda authorization, x_api_key: {"tenant": "home"},
        raising=False,
    )
    monkeypatch.setattr(
        "api.routers.stream.get_tenant_camera_ids",
        _allowed_camera_ids,
        raising=False,
    )
    with TestClient(make_app()) as client:
        response = client.post(
            "/api/stream/ingest/cam-1",
            content=b"not-ts",
            headers={"X-API-Key": "trio_test_key", "Content-Type": "text/plain"},
        )
    assert response.status_code == 415


def test_post_ingest_rejects_unknown_camera(monkeypatch) -> None:
    monkeypatch.setattr(
        "api.routers.stream.require_api_key_auth",
        lambda authorization, x_api_key: {"tenant": "home"},
        raising=False,
    )
    monkeypatch.setattr(
        "api.routers.stream.get_tenant_camera_ids",
        _allowed_camera_ids,
        raising=False,
    )
    with TestClient(make_app(cameras=[{"id": "cam-2", "name": "Back Door"}])) as client:
        response = client.post(
            "/api/stream/ingest/cam-1",
            content=b"ts",
            headers={"X-API-Key": "trio_test_key", "Content-Type": "video/mp2t"},
        )
    assert response.status_code == 404


def test_post_ingest_rejects_forbidden_camera(monkeypatch) -> None:
    monkeypatch.setattr(
        "api.routers.stream.require_api_key_auth",
        lambda authorization, x_api_key: {"tenant": "home"},
        raising=False,
    )
    monkeypatch.setattr(
        "api.routers.stream.get_tenant_camera_ids",
        _forbidden_camera_ids,
        raising=False,
    )
    with TestClient(make_app()) as client:
        response = client.post(
            "/api/stream/ingest/cam-1",
            content=b"ts",
            headers={"X-API-Key": "trio_test_key", "Content-Type": "video/mp2t"},
        )
    assert response.status_code == 403


def test_post_ingest_returns_conflict_for_duplicate_camera(monkeypatch) -> None:
    monkeypatch.setattr(
        "api.routers.stream.require_api_key_auth",
        lambda authorization, x_api_key: {"tenant": "home"},
        raising=False,
    )
    monkeypatch.setattr(
        "api.routers.stream.get_tenant_camera_ids",
        _allowed_camera_ids,
        raising=False,
    )
    app = make_app()
    app.state.stream_orchestrator.raise_conflict = True
    with TestClient(app) as client:
        response = client.post(
            "/api/stream/ingest/cam-1",
            content=b"ts",
            headers={"X-API-Key": "trio_test_key", "Content-Type": "video/mp2t"},
        )
    assert response.status_code == 409


def test_post_ingest_streams_body_and_returns_204(monkeypatch) -> None:
    monkeypatch.setattr(
        "api.routers.stream.require_api_key_auth",
        lambda authorization, x_api_key: {"tenant": "home"},
        raising=False,
    )
    monkeypatch.setattr(
        "api.routers.stream.get_tenant_camera_ids",
        _allowed_camera_ids,
        raising=False,
    )
    app = make_app()
    with TestClient(app) as client:
        response = client.post(
            "/api/stream/ingest/cam-1",
            content=b"\x47" * 376,
            headers={"X-API-Key": "trio_test_key", "Content-Type": "video/mp2t"},
        )
    assert response.status_code == 204
    assert app.state.stream_orchestrator.calls == [("cam-1", b"\x47" * 376)]


def test_post_ingest_logs_request_acceptance(monkeypatch, caplog) -> None:
    monkeypatch.setattr(
        "api.routers.stream.require_api_key_auth",
        lambda authorization, x_api_key: {"tenant": "home"},
        raising=False,
    )
    monkeypatch.setattr(
        "api.routers.stream.get_tenant_camera_ids",
        _allowed_camera_ids,
        raising=False,
    )
    app = make_app()

    with caplog.at_level(logging.INFO, logger="api.routers.stream"):
        with TestClient(app) as client:
            response = client.post(
                "/api/stream/ingest/cam-1",
                content=b"\x47" * 188,
                headers={"X-API-Key": "trio_test_key", "Content-Type": "video/mp2t"},
            )

    assert response.status_code == 204
    assert "Accepted HTTP MPEG-TS ingest request for camera cam-1" in caplog.text


def test_post_ingest_accepts_streaming_chunked_body(monkeypatch) -> None:
    monkeypatch.setattr(
        "api.routers.stream.require_api_key_auth",
        lambda authorization, x_api_key: {"tenant": "home"},
        raising=False,
    )
    monkeypatch.setattr(
        "api.routers.stream.get_tenant_camera_ids",
        _allowed_camera_ids,
        raising=False,
    )
    app = make_app()

    def body_chunks():
        yield b"\x47" * 188
        yield b"\x47" * 188

    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/api/stream/ingest/cam-1",
            headers={"X-API-Key": "trio_test_key", "Content-Type": "video/mp2t"},
            content=body_chunks(),
        ) as response:
            assert response.status_code == 204

    assert app.state.stream_orchestrator.calls == [("cam-1", b"\x47" * 376)]


def test_post_ingest_suppresses_idle_timeout(monkeypatch) -> None:
    monkeypatch.setattr(
        "api.routers.stream.require_api_key_auth",
        lambda authorization, x_api_key: {"tenant": "home"},
        raising=False,
    )
    monkeypatch.setattr(
        "api.routers.stream.get_tenant_camera_ids",
        _allowed_camera_ids,
        raising=False,
    )
    app = make_app()

    async def raise_timeout(camera_id: str, request):
        del camera_id, request
        raise TimeoutError("HTTP MPEG-TS ingest idle timeout")

    app.state.stream_orchestrator.ingest_http_mpegts = raise_timeout
    with TestClient(app) as client:
        response = client.post(
            "/api/stream/ingest/cam-1",
            content=b"\x47" * 188,
            headers={"X-API-Key": "trio_test_key", "Content-Type": "video/mp2t"},
        )

    assert response.status_code == 204


def test_post_ingest_suppresses_client_disconnect(monkeypatch) -> None:
    monkeypatch.setattr(
        "api.routers.stream.require_api_key_auth",
        lambda authorization, x_api_key: {"tenant": "home"},
        raising=False,
    )
    monkeypatch.setattr(
        "api.routers.stream.get_tenant_camera_ids",
        _allowed_camera_ids,
        raising=False,
    )
    app = make_app()

    async def raise_disconnect(camera_id: str, request):
        del camera_id, request
        raise ClientDisconnect()

    app.state.stream_orchestrator.ingest_http_mpegts = raise_disconnect
    with TestClient(app) as client:
        response = client.post(
            "/api/stream/ingest/cam-1",
            content=b"\x47" * 188,
            headers={"X-API-Key": "trio_test_key", "Content-Type": "video/mp2t"},
        )

    assert response.status_code == 204


def test_whip_routes_are_absent() -> None:
    with TestClient(make_app()) as client:
        response = client.post(
            "/api/stream/whip",
            content="offer",
            headers={"Content-Type": "application/sdp"},
        )
    assert response.status_code == 404
