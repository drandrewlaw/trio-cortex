from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac

from fastapi.testclient import TestClient

from api.server import create_app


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


class FakePipeline:
    def __init__(self, camera_id: str, pipeline_id: str):
        self.camera_id = camera_id
        self.pipeline_id = pipeline_id
        self.initialized = False

    def init_components(self) -> None:
        self.initialized = True


async def fake_run_stream_session(pipeline, session) -> None:
    del pipeline, session
    await asyncio.sleep(60)


def _demo_token(username: str = "test", tenant: str = "test", secret: str = "dev-secret") -> str:
    payload = base64.b64encode(f"{username}:{tenant}".encode()).decode()
    sig = hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()[:32]
    return f"{payload}.{sig}"


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {_demo_token()}"}


def test_app_lifespan_and_stream_session_lifecycle(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("TRIO_DB_PATH", str(tmp_path / "trio_cortex_smoke.db"))
    monkeypatch.setattr("cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider)
    monkeypatch.setattr("cortex.orchestrator.stream_orchestrator.RTSPProvider", FakeProvider)
    monkeypatch.setattr("cortex.orchestrator.analysis_bridge.UnifiedPipeline", FakePipeline)
    monkeypatch.setattr("cortex.orchestrator.analysis_bridge.run_stream_session", fake_run_stream_session)

    with TestClient(create_app()) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        created = client.post(
            "/api/stream/sessions",
            json={"source_url": "https://youtube.com/watch?v=abc", "camera_id": "cam-smoke"},
            headers=_auth_headers(),
        )
        assert created.status_code == 201
        created_body = created.json()
        assert created_body["provider_type"] == "youtube"
        assert created_body["state"] == "active"
        session_id = created_body["session_id"]

        listed = client.get("/api/stream/sessions", headers=_auth_headers())
        assert listed.status_code == 200
        assert [item["session_id"] for item in listed.json()] == [session_id]

        detail = client.get(f"/api/stream/sessions/{session_id}", headers=_auth_headers())
        assert detail.status_code == 200
        assert detail.json()["session_id"] == session_id

        attach = client.post(
            f"/api/stream/sessions/{session_id}/analyze",
            json={"camera_id": "cam-smoke"},
            headers=_auth_headers(),
        )
        assert attach.status_code == 200
        assert attach.json() == {"attached": True, "pipeline_task_id": session_id}
        assert client.app.state.stream_orchestrator._bridge.is_attached(session_id) is True

        detach = client.delete(f"/api/stream/sessions/{session_id}/analyze", headers=_auth_headers())
        assert detach.status_code == 200
        assert detach.json() == {"detached": True}
        assert client.app.state.stream_orchestrator._bridge.is_attached(session_id) is False

        deleted = client.delete(f"/api/stream/sessions/{session_id}", headers=_auth_headers())
        assert deleted.status_code == 204

        closed = client.get(f"/api/stream/sessions/{session_id}", headers=_auth_headers())
        assert closed.status_code == 200
        assert closed.json()["state"] == "closed"


def test_removed_whip_and_legacy_jpeg_ingest_routes_return_404(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("TRIO_DB_PATH", str(tmp_path / "trio_cortex_smoke.db"))

    with TestClient(create_app()) as client:
        assert client.post(
            "/api/stream/whip",
            content="offer",
            headers={"Content-Type": "application/sdp"},
        ).status_code == 404
        assert client.post(
            "/api/stream/ingest",
            json={"camera_id": "cam-1", "image_b64": "abcd"},
        ).status_code == 404
        assert client.post("/api/stream/heartbeat", params={"camera_id": "cam-1"}).status_code == 404
        assert client.get("/api/stream/snapshot/cam-1").status_code == 404
