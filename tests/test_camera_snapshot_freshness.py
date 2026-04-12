from __future__ import annotations

import asyncio
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routers.cameras import SNAPSHOT_TTL, _snapshot_cache, router as cameras_router
from api.store import CameraSnapshotRecord, EventStore


class FakeStore:
    def __init__(self, disk_snapshot: CameraSnapshotRecord | None = None) -> None:
        self.disk_snapshot = disk_snapshot
        self.saved_snapshots: list[tuple[str, bytes, str | None]] = []
        self._db = None
        self.cameras = [
            {
                "id": "cam-edge",
                "name": "Edge Relay",
                "source_url": "rtsp://example.test/stream",
                "watch_condition": "",
                "intent": "",
                "intent_config": {},
                "enabled": True,
                "created_at": "2026-04-11T00:00:00Z",
                "metadata": {},
                "tenant": "test",
            }
        ]

    async def list_cameras(self) -> list[dict]:
        return list(self.cameras)

    async def get_camera_snapshot_record(
        self, camera_id: str
    ) -> CameraSnapshotRecord | None:
        assert camera_id == "cam-edge"
        return self.disk_snapshot

    async def save_camera_snapshot(
        self,
        camera_id: str,
        jpeg_bytes: bytes,
        captured_at: str | None = None,
    ) -> None:
        self.saved_snapshots.append((camera_id, jpeg_bytes, captured_at))


def _enable_auth(monkeypatch) -> None:
    monkeypatch.setattr(
        "api.routers.auth._AUTH_DB_URL", "postgresql://fake", raising=False
    )
    monkeypatch.setattr(
        "api.routers.auth._lookup_session",
        lambda token: {
            "id": "u-test",
            "name": "Test",
            "email": "test@test.com",
            "role": "member",
            "tenant": "test",
            "company": "",
        },
    )


def _make_app(store: FakeStore) -> FastAPI:
    app = FastAPI()
    app.state.event_store = store
    app.include_router(cameras_router)
    return app


def test_camera_snapshot_returns_fresh_disk_snapshot_with_metadata(monkeypatch) -> None:
    _snapshot_cache.clear()
    _enable_auth(monkeypatch)
    captured_at = "2026-04-11T12:00:00Z"
    store = FakeStore(
        disk_snapshot=CameraSnapshotRecord(
            jpeg_bytes=b"disk-frame",
            captured_at=captured_at,
            captured_at_epoch=time.time(),
        )
    )
    app = _make_app(store)

    async def _unexpected_capture(source_url: str) -> bytes:
        raise AssertionError(f"unexpected live capture for {source_url}")

    monkeypatch.setattr("api.routers.cameras._capture_snapshot", _unexpected_capture)

    with TestClient(app) as client:
        response = client.get(
            "/api/cameras/cam-edge/snapshot",
            headers={"Authorization": "Bearer any-token"},
        )

    assert response.status_code == 200
    assert response.content == b"disk-frame"
    assert response.headers["x-frame-captured-at"] == captured_at
    assert response.headers["x-frame-source"] == "disk_cache"
    _snapshot_cache.clear()


def test_camera_snapshot_recaptures_stale_disk_snapshot(monkeypatch) -> None:
    _snapshot_cache.clear()
    _enable_auth(monkeypatch)
    store = FakeStore(
        disk_snapshot=CameraSnapshotRecord(
            jpeg_bytes=b"stale-frame",
            captured_at="2026-04-11T11:00:00Z",
            captured_at_epoch=time.time() - SNAPSHOT_TTL - 5,
        )
    )
    app = _make_app(store)

    async def _capture_snapshot(source_url: str) -> bytes:
        assert source_url == "rtsp://example.test/stream"
        return b"live-frame"

    monkeypatch.setattr("api.routers.cameras._capture_snapshot", _capture_snapshot)

    with TestClient(app) as client:
        response = client.get(
            "/api/cameras/cam-edge/snapshot",
            headers={"Authorization": "Bearer any-token"},
        )

    assert response.status_code == 200
    assert response.content == b"live-frame"
    assert response.headers["x-frame-source"] == "live"
    assert response.headers["x-frame-captured-at"].endswith("Z")
    assert store.saved_snapshots == [
        ("cam-edge", b"live-frame", response.headers["x-frame-captured-at"])
    ]
    _snapshot_cache.clear()


def test_camera_snapshot_fresh_query_bypasses_memory_and_disk_cache(
    monkeypatch,
) -> None:
    _snapshot_cache.clear()
    _enable_auth(monkeypatch)
    store = FakeStore(
        disk_snapshot=CameraSnapshotRecord(
            jpeg_bytes=b"disk-frame",
            captured_at="2026-04-11T12:00:00Z",
            captured_at_epoch=time.time(),
        )
    )
    app = _make_app(store)

    _snapshot_cache["cam-edge"] = CameraSnapshotRecord(
        jpeg_bytes=b"cached-frame",
        captured_at="2026-04-11T12:00:01Z",
        captured_at_epoch=time.time(),
    )

    async def _capture_snapshot(source_url: str) -> bytes:
        assert source_url == "rtsp://example.test/stream"
        return b"forced-live-frame"

    monkeypatch.setattr("api.routers.cameras._capture_snapshot", _capture_snapshot)

    with TestClient(app) as client:
        response = client.get(
            "/api/cameras/cam-edge/snapshot?fresh=1",
            headers={"Authorization": "Bearer any-token"},
        )

    assert response.status_code == 200
    assert response.content == b"forced-live-frame"
    assert response.headers["x-frame-source"] == "live"
    assert store.saved_snapshots == [
        ("cam-edge", b"forced-live-frame", response.headers["x-frame-captured-at"])
    ]
    _snapshot_cache.clear()


def test_event_store_snapshot_record_preserves_capture_metadata(tmp_path) -> None:
    store = EventStore(frames_dir=str(tmp_path))
    captured_at = "2026-04-11T12:34:56Z"

    asyncio.run(
        store.save_camera_snapshot("cam-edge", b"frame", captured_at=captured_at)
    )
    record = asyncio.run(store.get_camera_snapshot_record("cam-edge"))

    assert record is not None
    assert record.jpeg_bytes == b"frame"
    assert record.captured_at == captured_at
