from __future__ import annotations

import asyncio
import sqlite3
import threading
from pathlib import Path


from cortex.db import TrioDB
from cortex.orchestrator.stream_orchestrator import StreamOrchestrator
from cortex.stream.config import StreamSettings
from cortex.stream.manager import StreamManager
from cortex.stream.types import ProviderType, SessionState
from scripts.migrate_stream_sessions import migrate_sqlite


class FakeBridge:
    async def attach(self, session, camera_id=None):
        del session, camera_id
        return "task"

    async def detach(self, session_id):
        del session_id

    def is_attached(self, session_id):
        del session_id
        return False


def make_db(tmp_path: Path) -> TrioDB:
    db = TrioDB(str(tmp_path / "stream_persistence.db"))
    db.initialize()
    return db


def test_save_stream_session_and_get_stream_session_round_trip(tmp_path) -> None:
    db = make_db(tmp_path)
    manager = StreamManager(StreamSettings(), db=db)

    session = manager.create_session(
        "rtsp://camera", ProviderType.RTSP, session_id="sess-1"
    )
    session.metadata["camera_id"] = "cam-1"
    manager.persist_session(session)

    record = asyncio.run(db.get_stream_session("sess-1"))

    assert record is not None
    assert record["session_id"] == "sess-1"
    assert record["provider_type"] == "rtsp"
    assert record["metadata"] == {"camera_id": "cam-1"}
    db.close()


def test_update_stream_session_state_changes_state(tmp_path) -> None:
    db = make_db(tmp_path)
    manager = StreamManager(StreamSettings(), db=db)
    manager.create_session("rtsp://camera", ProviderType.RTSP, session_id="sess-1")

    asyncio.run(
        db.update_stream_session_state(
            "sess-1",
            "active",
            error="none",
        )
    )

    record = asyncio.run(db.get_stream_session("sess-1"))
    assert record is not None
    assert record["state"] == "active"
    assert record["error"] == "none"
    db.close()


def test_get_active_stream_sessions_excludes_closed_and_draining(tmp_path) -> None:
    db = make_db(tmp_path)
    manager = StreamManager(StreamSettings(), db=db)
    active = manager.create_session(
        "rtsp://active", ProviderType.RTSP, session_id="active"
    )
    closing = manager.create_session(
        "rtsp://closing", ProviderType.RTSP, session_id="closing"
    )
    closed = manager.create_session(
        "rtsp://closed", ProviderType.RTSP, session_id="closed"
    )

    active.transition_to(SessionState.CONNECTING)
    closing.transition_to(SessionState.CONNECTING)
    closing.transition_to(SessionState.ACTIVE)
    closing.transition_to(SessionState.DRAINING)
    closed.transition_to(SessionState.CONNECTING)
    closed.transition_to(SessionState.FAILED)
    closed.transition_to(SessionState.CLOSED)

    records = asyncio.run(db.get_active_stream_sessions())

    assert {record["session_id"] for record in records} == {"active"}
    db.close()


def test_delete_stream_session_removes_record(tmp_path) -> None:
    db = make_db(tmp_path)
    manager = StreamManager(StreamSettings(), db=db)
    manager.create_session("rtsp://camera", ProviderType.RTSP, session_id="sess-1")

    asyncio.run(db.delete_stream_session("sess-1"))

    assert asyncio.run(db.get_stream_session("sess-1")) is None
    db.close()


def test_manager_create_and_close_persist_closed_state(tmp_path) -> None:
    db = make_db(tmp_path)
    manager = StreamManager(StreamSettings(), db=db)

    session = manager.create_session(
        "rtsp://camera", ProviderType.RTSP, session_id="sess-1"
    )
    session.transition_to(SessionState.CONNECTING)
    session.transition_to(SessionState.ACTIVE)
    manager.close_session("sess-1")

    record = asyncio.run(db.get_stream_session("sess-1"))
    assert record is not None
    assert record["state"] == "closed"
    assert record["closed_at"]
    db.close()


def test_startup_recovery_marks_stale_sessions_closed(tmp_path, monkeypatch) -> None:
    db = make_db(tmp_path)
    manager = StreamManager(StreamSettings(), db=db)

    session = manager.create_session(
        "https://youtube.com/watch?v=abc",
        ProviderType.YOUTUBE,
        session_id="sess-1",
    )
    session.transition_to(SessionState.CONNECTING)
    session.transition_to(SessionState.ACTIVE)

    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.apply_decoder_bypass", lambda: None
    )

    async def fake_reaper(stream_manager, settings):
        del stream_manager, settings
        return None

    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.start_orphan_reaper", fake_reaper
    )
    orchestrator = StreamOrchestrator(manager, FakeBridge(), StreamSettings())
    asyncio.run(orchestrator.startup())

    record = asyncio.run(db.get_stream_session("sess-1"))
    assert record is not None
    assert record["state"] == "closed"
    assert record["error"] == "Server restarted"
    db.close()


def test_migration_adds_session_id_column_to_observations(tmp_path) -> None:
    db_path = tmp_path / "migration.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE observations (id TEXT PRIMARY KEY)")
    conn.commit()
    conn.close()

    migrate_sqlite(str(db_path))

    conn = sqlite3.connect(db_path)
    columns = {
        row[1] for row in conn.execute("PRAGMA table_info(observations)").fetchall()
    }
    conn.close()

    assert "session_id" in columns


def test_pg_bootstrap_ensures_pgvector_extension(monkeypatch) -> None:
    """_ensure_tables_pg() only ensures the pgvector extension.
    Table DDL is managed by yoyo-migrations."""
    executed = []

    class FakeCursor:
        def execute(self, sql):
            executed.append(sql)

        def fetchone(self):
            return [True]

    class FakeConn:
        def __init__(self):
            self.cursor_obj = FakeCursor()
            self.committed = False
            self.rolled_back = False

        def cursor(self):
            return self.cursor_obj

        def commit(self):
            self.committed = True

        def rollback(self):
            self.rolled_back = True

    db = TrioDB("ignored.db")
    db._is_pg = True
    db._conn = FakeConn()

    db._ensure_tables_pg()

    assert any("CREATE EXTENSION IF NOT EXISTS vector" in sql for sql in executed)
    assert not any("CREATE TABLE" in sql for sql in executed)
    assert db._conn.committed is True


def test_pg_read_queries_rollback_after_fetch(monkeypatch) -> None:
    class FakeCursor:
        def __init__(self):
            self.executed = []

        def execute(self, sql, params=()):
            self.executed.append((sql, params))

        def fetchall(self):
            return [
                (
                    "sess-1",
                    "rtsp",
                    "rtsp://camera",
                    "active",
                    "2026-04-01T19:31:00",
                    None,
                    None,
                    {"camera_id": "cam-1"},
                    None,
                    0,
                )
            ]

        def close(self):
            return None

    class FakeConn:
        def __init__(self):
            self.cursor_obj = FakeCursor()
            self.rollback_calls = 0

        def cursor(self):
            return self.cursor_obj

        def rollback(self):
            self.rollback_calls += 1

    db = TrioDB("ignored.db")
    db._is_pg = True
    db._conn = FakeConn()
    monkeypatch.setattr(db, "_ensure_stream_sessions_table", lambda: None)

    record = asyncio.run(db.get_stream_session("sess-1"))

    assert record is not None
    assert record["session_id"] == "sess-1"
    assert db._conn.rollback_calls == 1


def test_background_thread_persistence_uses_bound_runtime_loop(tmp_path) -> None:
    db = make_db(tmp_path)
    manager = StreamManager(StreamSettings(), db=db)
    started = threading.Event()
    finished = threading.Event()

    async def run():
        manager.bind_runtime_loop()
        session = manager.create_session(
            "rtsp://camera", ProviderType.RTSP, session_id="sess-thread"
        )

        def worker():
            started.set()
            session.transition_to(SessionState.CONNECTING)
            finished.set()

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        assert started.wait(timeout=1.0) is True
        await manager.flush_persistence()
        thread.join(timeout=1.0)
        assert finished.is_set() is True

    asyncio.run(run())

    record = asyncio.run(db.get_stream_session("sess-thread"))
    assert record is not None
    assert record["state"] == "connecting"
    db.close()


def test_flush_persistence_logs_errors(monkeypatch) -> None:
    logged = []

    class FakeLogger:
        def error(self, message, *args, **kwargs):
            logged.append((message, args, kwargs))

    monkeypatch.setattr("cortex.stream.manager.logger", FakeLogger())

    async def run() -> None:
        manager = StreamManager(StreamSettings())
        future = asyncio.get_running_loop().create_future()
        manager._track_persistence_future(future)
        asyncio.get_running_loop().call_soon(
            future.set_exception,
            RuntimeError("db offline"),
        )
        await manager.flush_persistence()

    asyncio.run(run())

    assert logged
    assert "Failed to persist stream session state" in logged[0][0]
