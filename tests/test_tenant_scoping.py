from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routers.cameras import router as cameras_router
from api.store import CameraSnapshotRecord


class CameraStore:
    def __init__(self) -> None:
        self.cameras = [
            {
                "id": "cam-foreign",
                "name": "Foreign Camera",
                "source_url": "rtsp://example.test/stream",
                "watch_condition": "",
                "intent": "",
                "intent_config": {},
                "enabled": True,
                "created_at": "2026-04-03T00:00:00Z",
                "metadata": {},
                "tenant": "other-tenant",
            }
        ]
        self.deleted_ids: list[str] = []

    async def list_cameras(self) -> list[dict]:
        return list(self.cameras)

    async def get_camera_snapshot(self, camera_id: str) -> bytes | None:
        del camera_id
        return None

    async def get_camera_snapshot_record(
        self, camera_id: str
    ) -> CameraSnapshotRecord | None:
        del camera_id
        return None

    async def delete_camera(self, camera_id: str) -> bool:
        self.deleted_ids.append(camera_id)
        return True

    async def save_camera_snapshot(
        self,
        camera_id: str,
        jpeg_bytes: bytes,
        captured_at: str | None = None,
    ) -> None:
        del camera_id, jpeg_bytes, captured_at


def _enable_auth_with_tenant(monkeypatch, tenant: str = "unknownscope") -> None:
    monkeypatch.setattr(
        "api.routers.auth._AUTH_DB_URL", "postgresql://fake", raising=False
    )
    monkeypatch.setattr(
        "api.routers.auth._lookup_session",
        lambda token: {
            "id": f"u-{tenant}",
            "name": tenant,
            "email": f"{tenant}@test.com",
            "role": "member",
            "tenant": tenant,
            "company": "",
        },
    )


def test_camera_snapshot_denies_authenticated_tenant_without_resolved_scope(
    monkeypatch,
) -> None:
    _enable_auth_with_tenant(monkeypatch)
    app = FastAPI()
    app.state.event_store = CameraStore()
    app.include_router(cameras_router)

    with TestClient(app) as client:
        response = client.get(
            "/api/cameras/cam-foreign/snapshot",
            headers={"Authorization": "Bearer fake-token"},
        )

    assert response.status_code == 404


def test_refresh_snapshots_returns_no_cameras_for_authenticated_tenant_without_resolved_scope(
    monkeypatch,
) -> None:
    _enable_auth_with_tenant(monkeypatch)
    store = CameraStore()
    app = FastAPI()
    app.state.event_store = store
    app.include_router(cameras_router)

    with TestClient(app) as client:
        response = client.post(
            "/api/cameras/refresh-snapshots",
            headers={"Authorization": "Bearer fake-token"},
        )

    assert response.status_code == 202
    assert response.json() == {"status": "no cameras"}
