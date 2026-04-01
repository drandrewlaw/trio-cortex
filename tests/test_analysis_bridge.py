from __future__ import annotations

import asyncio
from types import SimpleNamespace

from cortex.orchestrator.analysis_bridge import AnalysisBridge
from cortex.stream.types import SessionState


class FakePipeline:
    def __init__(self, camera_id: str, camera_name: str):
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.initialized = False

    def init_components(self) -> None:
        self.initialized = True


async def _fake_run_stream_session(pipeline, session):
    del session
    await asyncio.sleep(0.1)
    return pipeline.camera_id


def test_attach_creates_async_task(monkeypatch) -> None:
    monkeypatch.setattr("cortex.orchestrator.analysis_bridge.UnifiedPipeline", FakePipeline)
    monkeypatch.setattr("cortex.orchestrator.analysis_bridge.run_stream_session", _fake_run_stream_session)
    bridge = AnalysisBridge()
    session = SimpleNamespace(session_id="sess-1")

    async def run():
        task_id = await bridge.attach(session, camera_id="cam-1")
        assert task_id == "sess-1"
        assert bridge.is_attached("sess-1") is True
        await bridge.detach("sess-1")

    asyncio.run(run())


def test_finished_task_is_removed_and_calls_completion_callback(monkeypatch) -> None:
    monkeypatch.setattr("cortex.orchestrator.analysis_bridge.UnifiedPipeline", FakePipeline)

    async def done_immediately(pipeline, session):
        del pipeline, session
        return None

    monkeypatch.setattr("cortex.orchestrator.analysis_bridge.run_stream_session", done_immediately)
    bridge = AnalysisBridge()
    session = SimpleNamespace(session_id="sess-finished")
    completed = []

    async def run():
        await bridge.attach(session, on_complete=completed.append)
        await asyncio.sleep(0)
        assert bridge.is_attached("sess-finished") is False

    asyncio.run(run())
    assert completed == ["sess-finished"]


def test_detach_cancels_task(monkeypatch) -> None:
    monkeypatch.setattr("cortex.orchestrator.analysis_bridge.UnifiedPipeline", FakePipeline)
    monkeypatch.setattr("cortex.orchestrator.analysis_bridge.run_stream_session", _fake_run_stream_session)
    bridge = AnalysisBridge()
    session = SimpleNamespace(session_id="sess-2")

    async def run():
        await bridge.attach(session)
        await bridge.detach("sess-2")
        assert bridge.is_attached("sess-2") is False

    asyncio.run(run())


def test_is_attached_reflects_task_state(monkeypatch) -> None:
    monkeypatch.setattr("cortex.orchestrator.analysis_bridge.UnifiedPipeline", FakePipeline)
    monkeypatch.setattr("cortex.orchestrator.analysis_bridge.run_stream_session", _fake_run_stream_session)
    bridge = AnalysisBridge()
    session = SimpleNamespace(session_id="sess-3")

    async def run():
        await bridge.attach(session)
        assert bridge.is_attached("sess-3") is True
        await bridge.detach("sess-3")
        assert bridge.is_attached("sess-3") is False

    asyncio.run(run())


def test_detach_on_missing_task_is_noop() -> None:
    bridge = AnalysisBridge()

    async def run():
        await bridge.detach("missing")
        assert bridge.is_attached("missing") is False

    asyncio.run(run())


def test_attach_skips_starting_task_if_session_closed_during_init(monkeypatch) -> None:
    monkeypatch.setattr("cortex.orchestrator.analysis_bridge.UnifiedPipeline", FakePipeline)
    started = {"ran": False}

    async def fake_run_stream_session(pipeline, session):
        del pipeline, session
        started["ran"] = True

    monkeypatch.setattr(
        "cortex.orchestrator.analysis_bridge.run_stream_session",
        fake_run_stream_session,
    )
    bridge = AnalysisBridge()
    session = SimpleNamespace(session_id="sess-closed", state=SessionState.CONNECTING)
    completed = []

    async def fake_to_thread(func, *args, **kwargs):
        func(*args, **kwargs)
        session.state = SessionState.CLOSED
        return None

    monkeypatch.setattr("cortex.orchestrator.analysis_bridge.asyncio.to_thread", fake_to_thread)

    async def run():
        task_id = await bridge.attach(session, on_complete=completed.append)
        assert task_id == "sess-closed"
        assert bridge.is_attached("sess-closed") is False

    asyncio.run(run())
    assert started["ran"] is False
    assert completed == ["sess-closed"]
