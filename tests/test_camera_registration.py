from __future__ import annotations

import asyncio
import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routers.cameras import router as cameras_router
from api.store import CameraSnapshotRecord, EventStore


class FakeStore:
    def __init__(self) -> None:
        self.created_payloads: list[dict] = []
        self.cameras: list[dict] = []
        self._db = None

    async def create_camera(self, camera: dict) -> tuple[str, bool]:
        self.created_payloads.append(camera)
        cam_id = camera.get("id") or "cam-created"
        existing = next((c for c in self.cameras if c["id"] == cam_id), None)
        was_created = existing is None
        if existing:
            existing["name"] = camera.get("name", existing["name"])
            existing["source_url"] = camera.get("source_url", existing["source_url"])
            existing["metadata"] = camera.get("metadata", existing["metadata"])
        else:
            self.cameras.insert(
                0,
                {
                    "id": cam_id,
                    "name": camera.get("name", ""),
                    "source_url": camera.get("source_url", ""),
                    "watch_condition": camera.get("watch_condition", ""),
                    "intent": camera.get("intent", ""),
                    "intent_config": camera.get("intent_config", {}),
                    "enabled": camera.get("enabled", True),
                    "created_at": "2026-04-02T00:00:00Z",
                    "metadata": camera.get("metadata", {}),
                    "tenant": camera.get("tenant", ""),
                },
            )
        return cam_id, was_created

    async def get_camera(self, camera_id: str) -> dict | None:
        return next((c for c in self.cameras if c["id"] == camera_id), None)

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


def make_app(store: FakeStore) -> FastAPI:
    app = FastAPI()
    app.state.event_store = store
    app.include_router(cameras_router)
    return app


def test_create_camera_stamps_authenticated_tenant(monkeypatch) -> None:
    store = FakeStore()
    app = make_app(store)

    monkeypatch.setattr(
        "api.routers.auth._AUTH_DB_URL", "postgresql://fake", raising=False
    )
    monkeypatch.setattr(
        "api.routers.auth._lookup_session",
        lambda token: {
            "id": "u-test",
            "name": "Test",
            "email": "test@test.com",
            "role": "test_analyst",
            "tenant": "test",
            "company": "",
        },
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/cameras",
            json={
                "name": "Edge Relay",
                "source_url": "/tmp/test-relay.mp4",
                "metadata": {
                    "managed_by": "trio-edge",
                    "ingest_transport": "http_mpegts",
                },
            },
            headers={"Authorization": "Bearer any-token-will-do"},
        )

    assert response.status_code == 201
    assert store.created_payloads[0]["tenant"] == "test"


def test_list_cameras_shows_tenant_owned_camera_even_without_name_keyword(
    monkeypatch,
) -> None:
    store = FakeStore()
    store.cameras = [
        {
            "id": "cam-edge",
            "name": "Edge Relay",
            "source_url": "/tmp/test-relay.mp4",
            "watch_condition": "",
            "intent": "",
            "intent_config": {},
            "enabled": True,
            "created_at": "2026-04-02T00:00:00Z",
            "metadata": {},
            "tenant": "test",
        }
    ]
    app = make_app(store)

    monkeypatch.setattr(
        "api.routers.auth._AUTH_DB_URL", "postgresql://fake", raising=False
    )
    monkeypatch.setattr(
        "api.routers.auth._lookup_session",
        lambda token: {
            "id": "u-test",
            "name": "Test",
            "email": "test@test.com",
            "role": "test_analyst",
            "tenant": "test",
            "company": "",
        },
    )

    with TestClient(app) as client:
        response = client.get(
            "/api/cameras",
            headers={"Authorization": "Bearer any-token-will-do"},
        )

    assert response.status_code == 200
    cameras = response.json()
    assert [camera["id"] for camera in cameras] == ["cam-edge"]


class FakeCursor:
    def __init__(self) -> None:
        self._rows: list[tuple] = [("cam-edge", True)]

    async def fetchone(self) -> tuple:
        return self._rows[0] if self._rows else None

    async def fetchall(self) -> list[tuple]:
        return list(self._rows)


class FakeConn:
    def __init__(self) -> None:
        self.executed: list[tuple[str, list]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb

    async def execute(self, sql: str, params: list) -> FakeCursor:
        self.executed.append((sql, params))
        return FakeCursor()


class FakePool:
    def __init__(self, conn: FakeConn) -> None:
        self._conn = conn

    def connection(self) -> FakeConn:
        return self._conn


def test_event_store_create_camera_persists_metadata_json() -> None:
    store = EventStore()
    conn = FakeConn()
    store._pg_pool = FakePool(conn)

    asyncio.run(
        store.create_camera(
            {
                "id": "cam-edge",
                "name": "Edge Relay",
                "source_url": "/tmp/test-relay.mp4",
                "metadata": {
                    "managed_by": "trio-edge",
                    "ingest_transport": "http_mpegts",
                },
            }
        )
    )

    assert len(conn.executed) == 1
    _sql, params = conn.executed[0]
    assert params[0] == "cam-edge"
    assert params[8] == json.dumps(
        {
            "managed_by": "trio-edge",
            "ingest_transport": "http_mpegts",
        }
    )


def test_event_store_create_camera_persists_tenant_column() -> None:
    store = EventStore()
    conn = FakeConn()
    store._pg_pool = FakePool(conn)

    asyncio.run(
        store.create_camera(
            {
                "id": "cam-edge",
                "name": "Edge Relay",
                "source_url": "/tmp/test-relay.mp4",
                "tenant": "test",
            }
        )
    )

    _sql, params = conn.executed[0]
    assert "tenant" in _sql
    assert params[9] == "test"


def test_create_camera_rejects_unauthenticated(monkeypatch) -> None:
    store = FakeStore()
    app = make_app(store)

    monkeypatch.setattr(
        "api.routers.auth._AUTH_DB_URL", "postgresql://fake", raising=False
    )
    monkeypatch.setattr("api.routers.auth._lookup_session", lambda token: None)

    with TestClient(app) as client:
        response = client.post(
            "/api/cameras",
            json={
                "name": "Hacker Camera",
                "source_url": "/tmp/hack.mp4",
            },
        )

    assert response.status_code == 401
    assert len(store.created_payloads) == 0


def test_create_camera_accepts_api_key_auth(monkeypatch) -> None:
    store = FakeStore()
    app = make_app(store)

    monkeypatch.setattr(
        "api.routers.auth._AUTH_DB_URL", "postgresql://fake", raising=False
    )
    monkeypatch.setattr("api.routers.auth._lookup_session", lambda token: None)
    monkeypatch.setattr(
        "api.routers.auth._lookup_api_key",
        lambda raw_key: {
            "id": "key-test",
            "user_id": "u-test",
            "tenant": "test",
            "enabled": True,
        },
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/cameras",
            json={
                "name": "API Key Camera",
                "source_url": "/tmp/key.mp4",
            },
            headers={"X-API-Key": "trio_test_key"},
        )

    assert response.status_code == 201
    assert len(store.created_payloads) == 1
    assert store.created_payloads[0]["tenant"] == "test"


def test_create_camera_idempotent_returns_200_on_duplicate(monkeypatch) -> None:
    store = FakeStore()
    app = make_app(store)

    monkeypatch.setattr(
        "api.routers.auth._AUTH_DB_URL", "postgresql://fake", raising=False
    )
    monkeypatch.setattr(
        "api.routers.auth._lookup_session",
        lambda token: {
            "id": "u-test",
            "name": "Test",
            "email": "test@test.com",
            "role": "test_analyst",
            "tenant": "test",
            "company": "",
        },
    )

    payload = {
        "name": "Edge Relay",
        "source_url": "/tmp/test-relay.mp4",
        "metadata": {"managed_by": "trio-edge"},
    }

    with TestClient(app) as client:
        headers = {"Authorization": "Bearer any-token-will-do"}

        r1 = client.post("/api/cameras", json=payload, headers=headers)
        assert r1.status_code == 201
        cam1 = r1.json()

        r2 = client.post("/api/cameras", json=payload, headers=headers)
        assert r2.status_code == 200
        cam2 = r2.json()

        assert cam1["id"] == cam2["id"]

        r3 = client.post(
            "/api/cameras",
            json={
                "name": "Updated Relay",
                "source_url": "/tmp/new-url.mp4",
                "metadata": {"managed_by": "trio-edge", "updated": True},
            },
            headers=headers,
        )
        assert r3.status_code == 200
        cam3 = r3.json()
        assert cam3["name"] == "Updated Relay"
        assert cam3["source_url"] == "/tmp/new-url.mp4"
