from __future__ import annotations

import asyncio
from types import SimpleNamespace

from cortex.orchestrator.analysis_bridge import AnalysisBridge
from cortex.orchestrator.camera_registry import get_registry, reset_registry
from cortex.stream.media.source import MediaBuffer


class FakePipeline:
    def __init__(self, camera_id: str, camera_name: str = ""):
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.initialized = False
        self.finish_calls = 0

    def init_components(self) -> None:
        self.initialized = True

    def finish(self) -> None:
        self.finish_calls += 1


async def _fake_run_stream_session(pipeline, session, **_kwargs):
    """Never finishes — keeps the analysis_task alive for tests."""
    del pipeline, session
    await asyncio.sleep(10)


def _patch_bridge(monkeypatch):
    """Patch registry pipeline creation and bridge execution for isolation."""
    reset_registry()
    monkeypatch.setattr(
        "cortex.orchestrator.camera_registry._create_pipeline",
        lambda cid: FakePipeline(cid),
    )
    monkeypatch.setattr(
        "cortex.orchestrator.analysis_bridge.run_stream_session",
        _fake_run_stream_session,
    )


def test_attach_creates_async_task(monkeypatch) -> None:
    _patch_bridge(monkeypatch)
    bridge = AnalysisBridge()
    session = SimpleNamespace(session_id="sess-1")

    async def run():
        task_id = await bridge.attach(session, camera_id="cam-1")
        assert task_id == "sess-1"
        assert bridge.is_attached("sess-1") is True
        await bridge.detach("sess-1")

    asyncio.run(run())


def test_finished_task_is_removed_and_calls_completion_callback(monkeypatch) -> None:
    reset_registry()
    monkeypatch.setattr(
        "cortex.orchestrator.camera_registry._create_pipeline",
        lambda cid: FakePipeline(cid),
    )

    async def done_immediately(pipeline, session, **_kwargs):
        del pipeline, session
        return None

    monkeypatch.setattr(
        "cortex.orchestrator.analysis_bridge.run_stream_session", done_immediately
    )
    bridge = AnalysisBridge()
    session = SimpleNamespace(session_id="sess-finished")
    completed = []

    async def run():
        await bridge.attach(session, on_complete=completed.append)
        # Give the background task time to run _init_and_run → to_thread → done_immediately
        await asyncio.sleep(0.1)
        assert bridge.is_attached("sess-finished") is False

    asyncio.run(run())
    assert completed == ["sess-finished"]


def test_detach_cancels_task(monkeypatch) -> None:
    _patch_bridge(monkeypatch)
    bridge = AnalysisBridge()
    session = SimpleNamespace(session_id="sess-2")

    async def run():
        await bridge.attach(session)
        await bridge.detach("sess-2")
        assert bridge.is_attached("sess-2") is False

    asyncio.run(run())


def test_is_attached_reflects_task_state(monkeypatch) -> None:
    _patch_bridge(monkeypatch)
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


def test_multiple_subscribers_share_one_owner_runtime(monkeypatch) -> None:
    _patch_bridge(monkeypatch)
    bridge = AnalysisBridge()
    session_one = SimpleNamespace(
        session_id="sess-1",
        source_url="cam://1",
        media_buffer=MediaBuffer(),
    )
    session_two = SimpleNamespace(
        session_id="sess-2",
        source_url="cam://2",
        media_buffer=MediaBuffer(),
    )

    async def run():
        await bridge.attach(session_one, camera_id="cam-shared")
        await bridge.attach(session_two, camera_id="cam-shared")
        registry = get_registry()
        owner = registry.get_owner("cam-shared")
        assert registry.owner_count() == 1
        assert owner is not None
        assert owner.runtime.media_buffer is session_one.media_buffer
        assert owner.runtime.analysis_task is not None
        assert owner.runtime.pipeline.camera_id == "cam-shared"
        assert owner.subscribers == ["sess-1", "sess-2"]
        assert owner.runtime.media_buffer.consumer_count == 2
        assert bridge._tasks["sess-1"] is owner.runtime.analysis_task
        assert bridge._tasks["sess-2"] is owner.runtime.analysis_task
        await bridge.detach("sess-1")
        await bridge.detach("sess-2")

    asyncio.run(run())


def test_non_last_detach_keeps_shared_owner_runtime(monkeypatch) -> None:
    _patch_bridge(monkeypatch)
    bridge = AnalysisBridge()
    session_one = SimpleNamespace(
        session_id="sess-1",
        source_url="cam://shared",
        media_buffer=MediaBuffer(),
    )
    session_two = SimpleNamespace(
        session_id="sess-2",
        source_url="cam://shared",
        media_buffer=MediaBuffer(),
    )

    async def run():
        await bridge.attach(session_one, camera_id="cam-shared")
        await bridge.attach(session_two, camera_id="cam-shared")
        await asyncio.sleep(0.1)

        registry = get_registry()
        owner = registry.get_owner("cam-shared")
        assert owner is not None
        shared_task = owner.runtime.analysis_task

        await bridge.detach("sess-1")

        owner = registry.get_owner("cam-shared")
        assert owner is not None
        assert owner.runtime.analysis_task is shared_task
        assert not shared_task.done()
        assert owner.subscribers == ["sess-2"]
        assert owner.runtime.media_buffer.consumer_count == 1
        assert owner.runtime.pipeline.finish_calls == 0

        await bridge.detach("sess-2")
        assert registry.get_owner("cam-shared") is None

    asyncio.run(run())
