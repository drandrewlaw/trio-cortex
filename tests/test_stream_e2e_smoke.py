from __future__ import annotations

import asyncio
import os
import threading

import pytest

from fastapi.testclient import TestClient

from api.server import create_app


def _pg_available() -> bool:
    try:
        import psycopg  # noqa: F401

        return True
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(
    not _pg_available(),
    reason="psycopg_pool not installed — SQLite-only test env",
)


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


async def fake_run_stream_session(pipeline, session, **_kwargs) -> None:
    del pipeline, session
    await asyncio.sleep(60)


def test_app_lifespan_and_stream_session_lifecycle(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("TRIO_DB_PATH", str(tmp_path / "trio_cortex_smoke.db"))
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.RTSPProvider", FakeProvider
    )
    monkeypatch.setattr("pipeline_unified.UnifiedPipeline", FakePipeline)
    monkeypatch.setattr(
        "cortex.orchestrator.analysis_bridge.run_stream_session",
        fake_run_stream_session,
    )

    with TestClient(create_app()) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        created = client.post(
            "/api/stream/sessions",
            json={
                "source_url": "https://youtube.com/watch?v=abc",
                "camera_id": "cam-smoke",
            },
        )
        assert created.status_code == 201
        created_body = created.json()
        assert created_body["provider_type"] == "youtube"
        assert created_body["state"] == "active"
        session_id = created_body["session_id"]

        listed = client.get("/api/stream/sessions")
        assert listed.status_code == 200
        assert [item["session_id"] for item in listed.json()] == [session_id]

        detail = client.get(f"/api/stream/sessions/{session_id}")
        assert detail.status_code == 200
        assert detail.json()["session_id"] == session_id

        attach = client.post(
            f"/api/stream/sessions/{session_id}/analyze",
            json={"camera_id": "cam-smoke"},
        )
        assert attach.status_code == 200
        assert attach.json() == {"attached": True, "pipeline_task_id": session_id}
        assert (
            client.app.state.stream_orchestrator._bridge.is_attached(session_id) is True
        )

        detach = client.delete(f"/api/stream/sessions/{session_id}/analyze")
        assert detach.status_code == 200
        assert detach.json() == {"detached": True}
        assert (
            client.app.state.stream_orchestrator._bridge.is_attached(session_id)
            is False
        )

        deleted = client.delete(f"/api/stream/sessions/{session_id}")
        assert deleted.status_code == 204

        closed = client.get(f"/api/stream/sessions/{session_id}")
        assert closed.status_code == 200
        assert closed.json()["state"] == "closed"


def test_removed_legacy_ingest_routes_return_404(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("TRIO_DB_PATH", str(tmp_path / "trio_cortex_smoke.db"))

    with TestClient(create_app()) as client:
        assert (
            client.post(
                "/api/stream/ingest",
                json={"camera_id": "cam-1", "image_b64": "abcd"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/stream/heartbeat", params={"camera_id": "cam-1"}
            ).status_code
            == 404
        )
        assert client.get("/api/stream/snapshot/cam-1").status_code == 404


def test_app_lifespan_does_not_block_on_camera_autostart(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("TRIO_DB_PATH", str(tmp_path / "trio_cortex_autostart.db"))

    started = threading.Event()
    cancelled = threading.Event()

    async def fake_list_cameras(self):
        del self
        return [
            {
                "id": "cam-boot",
                "source_url": "https://youtube.com/watch?v=boot",
                "enabled": True,
            }
        ]

    async def fake_autostart(self, cameras):
        del self, cameras
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return 1

    monkeypatch.setattr("api.server.EventStore.list_cameras", fake_list_cameras)
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.StreamOrchestrator.autostart_enabled_cameras",
        fake_autostart,
    )

    with TestClient(create_app()) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert started.wait(timeout=2)

    assert cancelled.wait(timeout=2)
