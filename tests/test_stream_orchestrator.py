from __future__ import annotations

import asyncio
import logging

import pytest

from cortex.orchestrator.stream_orchestrator import StreamOrchestrator
from cortex.stream.config import StreamSettings
from cortex.stream.exceptions import MaxStreamsReached
from cortex.stream.manager import StreamManager
from cortex.stream.media.source import MediaBuffer
from cortex.stream.types import ProviderType, SessionState


class FakeBridge:
    def __init__(self):
        self.attached = []
        self.detached = []
        self._tasks: dict = {}
        self._session_camera_ids: dict = {}
        self._session_buffers: dict = {}
        self._completion_callbacks: dict = {}
        self._fake_task_counter = 0

    async def attach(self, session, camera_id=None, on_complete=None):
        self.attached.append((session.session_id, camera_id))
        self._session_camera_ids[session.session_id] = camera_id or session.session_id
        if session.session_id not in self._tasks:
            self._fake_task_counter += 1
            self._tasks[session.session_id] = f"task-{self._fake_task_counter}"
        if on_complete is not None:
            self.on_complete = on_complete
        return session.session_id

    async def detach(self, session_id):
        self.detached.append(session_id)
        self._tasks.pop(session_id, None)
        self._session_camera_ids.pop(session_id, None)

    def is_attached(self, session_id):
        return session_id in self._tasks and session_id in self._session_camera_ids

    def _handle_owner_task_done(self, camera_id, task):
        pass

    def register_session(self, session_id, camera_id, buffer):
        self._session_buffers[session_id] = buffer
        self._session_camera_ids[session_id] = camera_id

    def register_session_task(self, session_id, task):
        self._tasks[session_id] = task

    def get_session_buffer(self, session_id):
        return self._session_buffers.get(session_id)

    def get_camera_id_for_session(self, session_id):
        return self._session_camera_ids.get(session_id)

    def has_session_camera(self, session_id):
        return session_id in self._session_camera_ids

    def handle_owner_task_done(self, camera_id, task):
        self._handle_owner_task_done(camera_id, task)


class FakeProvider:
    def __init__(self, source_url, media_buffer, settings):
        self.source_url = source_url
        self.media_buffer = media_buffer
        self.settings = settings
        self.started = False
        self.stopped = False

    async def start(self):
        self.started = True

    async def stop(self):
        self.stopped = True

    def is_connected(self):
        return self.started and not self.stopped


class FakeHttpProvider:
    def __init__(self, source_url, media_buffer, settings=None, headers=None):
        self.source_url = source_url
        self.media_buffer = media_buffer
        self.headers = headers
        self.started = False
        self.stopped = False

    async def start(self):
        self.started = True

    async def stop(self):
        self.stopped = True

    def refresh_url(self, source_url):
        self.source_url = source_url

    def is_connected(self):
        return self.started and not self.stopped


def make_orchestrator(
    **settings_overrides,
) -> tuple[StreamOrchestrator, StreamManager, FakeBridge]:
    from cortex.orchestrator.camera_registry import reset_registry

    reset_registry()
    settings = StreamSettings(
        stream_max_streams=settings_overrides.pop("stream_max_streams", 10),
        **settings_overrides,
    )
    manager = StreamManager(settings)
    bridge = FakeBridge()
    return StreamOrchestrator(manager, bridge, settings), manager, bridge


def test_create_session_with_youtube_url(monkeypatch) -> None:
    orchestrator, manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    async def run():
        session = await orchestrator.create_session("https://youtube.com/watch?v=abc")
        assert session.provider_type == ProviderType.YOUTUBE
        assert session.state == SessionState.ACTIVE
        assert manager.get_session(session.session_id) is session

    asyncio.run(run())


def test_stop_session_detaches_analysis_then_closes(monkeypatch) -> None:
    orchestrator, manager, bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    async def run():
        session = await orchestrator.create_session("https://youtube.com/watch?v=abc")
        await orchestrator.attach_analysis(session.session_id, "cam-1")
        await orchestrator.stop_session(session.session_id)
        assert bridge.detached == [session.session_id]
        assert manager.get_session(session.session_id).state == SessionState.CLOSED

    asyncio.run(run())


def test_attach_and_detach_analysis_manage_job_ids(monkeypatch) -> None:
    orchestrator, _manager, bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    async def run():
        session = await orchestrator.create_session("https://youtube.com/watch?v=abc")
        task_id = await orchestrator.attach_analysis(session.session_id, "cam-2")
        assert task_id == session.session_id
        assert session.analysis_job_ids == [session.session_id]
        await orchestrator.detach_analysis(session.session_id)
        assert bridge.detached == [session.session_id]
        assert session.analysis_job_ids == []

    asyncio.run(run())


def test_registry_boot_provider_parity_rtsp(monkeypatch) -> None:
    from cortex.orchestrator.camera_registry import get_registry

    orchestrator, _manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.RTSPProvider", FakeProvider
    )

    owner = orchestrator.ensure_camera_owner(
        "cam-rtsp",
        "rtsp://camera.example/live",
    )
    provider = orchestrator.create_owner_ingest("cam-rtsp")

    assert get_registry().get_owner("cam-rtsp") is owner
    assert owner.owner_source.provider == "rtsp"
    assert owner.normalized_source == "rtsp://camera.example/live"
    assert isinstance(provider, FakeProvider)
    assert provider.source_url == "rtsp://camera.example/live"
    assert provider.media_buffer is owner.runtime.media_buffer


def test_registry_boot_provider_parity_hls(monkeypatch) -> None:
    from cortex.orchestrator.camera_registry import get_registry

    class FakeHLSResolverProvider:
        def __init__(self, source_url, media_buffer, settings=None, proxy_config=None):
            self.source_url = source_url
            self.media_buffer = media_buffer
            self.settings = settings
            self.proxy_config = proxy_config
            self.started = False
            self.stopped = False

        async def start(self):
            self.started = True

        async def stop(self):
            self.stopped = True

        def is_connected(self):
            return self.started and not self.stopped

    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.HLSResolverProvider",
        FakeHLSResolverProvider,
    )

    orchestrator, _manager, _bridge = make_orchestrator()

    owner = orchestrator.ensure_camera_owner(
        "cam-hls",
        "https://cdn.example.com/live/index.m3u8?token=secret",
    )
    provider = orchestrator.create_owner_ingest("cam-hls")

    assert get_registry().get_owner("cam-hls") is owner
    assert owner.owner_source.provider == "hls"
    assert owner.normalized_source == "https://cdn.example.com/live/index.m3u8"
    assert isinstance(provider, FakeHLSResolverProvider)
    assert provider.source_url == "https://cdn.example.com/live/index.m3u8?token=secret"
    assert provider.media_buffer is owner.runtime.media_buffer


def test_registry_boot_provider_parity_youtube(monkeypatch) -> None:
    from cortex.orchestrator.camera_registry import get_registry

    orchestrator, _manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    owner = orchestrator.ensure_camera_owner(
        "cam-youtube",
        "https://www.youtube.com/watch?v=abc123&t=42s",
    )
    provider = orchestrator.create_owner_ingest("cam-youtube")

    assert get_registry().get_owner("cam-youtube") is owner
    assert owner.owner_source.provider == "youtube"
    assert owner.owner_source.provider_data == {"youtube_id": "abc123"}
    assert owner.normalized_source == "youtube:abc123"
    assert isinstance(provider, FakeProvider)
    assert provider.source_url == "https://www.youtube.com/watch?v=abc123&t=42s"
    assert provider.media_buffer is owner.runtime.media_buffer


def test_registry_boot_provider_parity_earthcam(monkeypatch) -> None:
    from cortex.orchestrator.camera_registry import get_registry

    orchestrator, _manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.stream.providers.earthcam.FfmpegHttpIngest", FakeHttpProvider
    )
    monkeypatch.setattr(
        "earthcam_proxy.fetch_stream_url",
        lambda key: f"https://earthcam.example/{key}/index.m3u8?token=abc",
    )

    owner = orchestrator.ensure_camera_owner(
        "cam-earthcam",
        "earthcam://timessquare",
    )
    provider = orchestrator.create_owner_ingest("cam-earthcam")

    assert get_registry().get_owner("cam-earthcam") is owner
    assert owner.owner_source.provider == "earthcam"
    assert owner.owner_source.provider_data == {"earthcam_key": "timessquare"}
    assert owner.normalized_source == "earthcam://timessquare"
    assert provider.earthcam_key == "timessquare"
    assert provider.stream_url is None
    assert provider._provider is None
    assert provider._media_buffer is owner.runtime.media_buffer


def test_boot_autostart_creates_session_with_analysis(monkeypatch) -> None:
    from cortex.orchestrator.camera_registry import get_registry

    orchestrator, manager, bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    async def run():
        started = await orchestrator.autostart_enabled_cameras(
            [
                {
                    "id": "cam-boot",
                    "name": "Boot Camera",
                    "source_url": "https://youtube.com/watch?v=boot",
                    "enabled": True,
                },
                {
                    "id": "cam-disabled",
                    "source_url": "https://youtube.com/watch?v=disabled",
                    "enabled": False,
                },
            ]
        )

        registry = get_registry()
        owner = registry.get_owner("cam-boot")

        assert started == 1
        assert owner is not None
        assert owner.runtime.ingest_provider is not None
        assert len(owner.subscribers) == 1

        autostart_session_id = owner.subscribers[0]
        autostart_session = manager.get_session(autostart_session_id)
        assert autostart_session.state.value == "active"
        assert autostart_session.metadata.get("camera_id") == "cam-boot"
        assert autostart_session.metadata.get("auto_analyze") is True

        session = await orchestrator.create_session(
            "https://youtube.com/watch?v=boot",
            camera_id="cam-boot",
            auto_analyze=True,
        )

        assert registry.owner_count() == 1
        assert registry.get_owner("cam-boot") is owner
        assert len(owner.subscribers) == 2
        assert autostart_session_id in owner.subscribers
        assert session.session_id in owner.subscribers
        assert bridge.is_attached(autostart_session_id)
        assert bridge.is_attached(session.session_id)

    asyncio.run(run())


def test_autostart_enabled_cameras_uses_bounded_concurrency() -> None:
    orchestrator, _manager, _bridge = make_orchestrator(
        stream_autostart_max_concurrency=2
    )

    active = 0
    max_active = 0
    lock = asyncio.Lock()

    async def fake_create_session(*args, **kwargs):
        del args, kwargs
        nonlocal active, max_active
        async with lock:
            active += 1
            max_active = max(max_active, active)
        await asyncio.sleep(0.05)
        async with lock:
            active -= 1
        return object()

    orchestrator.create_session = fake_create_session

    async def run():
        started = await orchestrator.autostart_enabled_cameras(
            [
                {"id": "cam-1", "source_url": "rtsp://example/live1", "enabled": True},
                {"id": "cam-2", "source_url": "rtsp://example/live2", "enabled": True},
                {"id": "cam-3", "source_url": "rtsp://example/live3", "enabled": True},
            ]
        )

        assert started == 3
        assert max_active == 2

    asyncio.run(run())


def test_provider_constructor_failure_removes_session(monkeypatch) -> None:
    orchestrator, manager, _bridge = make_orchestrator()

    class ExplodingProvider:
        def __init__(self, source_url, media_buffer, settings):
            del source_url, media_buffer, settings
            raise RuntimeError("missing dependency")

    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", ExplodingProvider
    )

    async def run():
        with pytest.raises(RuntimeError):
            await orchestrator.create_session("https://youtube.com/watch?v=abc")
        assert manager.session_count() == 0
        assert manager.list_sessions()[0].state == SessionState.CLOSED

    asyncio.run(run())


def test_provider_start_failure_stops_provider_before_closing(monkeypatch) -> None:
    orchestrator, manager, _bridge = make_orchestrator()
    stopped = {"count": 0}

    class ExplodingProvider(FakeProvider):
        async def start(self):
            self.started = True
            raise RuntimeError("start failed")

        async def stop(self):
            stopped["count"] += 1
            await super().stop()

    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", ExplodingProvider
    )

    async def run():
        with pytest.raises(RuntimeError):
            await orchestrator.create_session("https://youtube.com/watch?v=abc")
        assert stopped["count"] == 1
        assert manager.session_count() == 0
        assert manager.list_sessions()[0].state == SessionState.CLOSED

    asyncio.run(run())


def test_auto_analyze_failure_stops_provider_before_closing(monkeypatch) -> None:
    orchestrator, manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )
    stopped = {"count": 0}

    async def fake_attach(self, session_id: str, camera_id: str | None = None) -> str:
        del self, session_id, camera_id
        raise RuntimeError("analysis failed")

    async def fake_stop(self):
        stopped["count"] += 1
        self.stopped = True

    monkeypatch.setattr(StreamOrchestrator, "attach_analysis", fake_attach)
    monkeypatch.setattr(FakeProvider, "stop", fake_stop)

    async def run():
        with pytest.raises(RuntimeError):
            await orchestrator.create_session(
                "https://youtube.com/watch?v=abc",
                auto_analyze=True,
            )
        assert stopped["count"] == 1
        assert manager.list_sessions()[0].state == SessionState.CLOSED

    asyncio.run(run())


def test_provider_start_timeout_fails_and_closes_session(monkeypatch) -> None:
    orchestrator, manager, _bridge = make_orchestrator(
        stream_provider_start_timeout_seconds=0.01
    )

    class SlowProvider(FakeProvider):
        async def start(self):
            await asyncio.sleep(0.05)

    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", SlowProvider
    )

    async def run():
        with pytest.raises(Exception, match="Timed out while starting stream provider"):
            await orchestrator.create_session("https://youtube.com/watch?v=abc")
        session = manager.list_sessions()[0]
        assert session.state == SessionState.CLOSED
        assert session.error == "Timed out while starting stream provider"

    asyncio.run(run())


def test_analysis_job_ids_clear_when_pipeline_finishes(monkeypatch) -> None:
    from cortex.orchestrator.analysis_bridge import AnalysisBridge

    orchestrator, manager, _bridge = make_orchestrator()
    orchestrator = StreamOrchestrator(manager, AnalysisBridge(), orchestrator._settings)
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    class FakePipeline:
        def __init__(self, camera_id, pipeline_id):
            self.camera_id = camera_id
            self.pipeline_id = pipeline_id

        def init_components(self):
            return None

    async def done_immediately(pipeline, session):
        del pipeline, session
        return None

    monkeypatch.setattr(
        "cortex.orchestrator.camera_registry._create_pipeline",
        lambda cid: FakePipeline(cid, cid),
    )
    monkeypatch.setattr(
        "cortex.orchestrator.analysis_bridge.run_stream_session", done_immediately
    )

    async def run():
        session = await orchestrator.create_session("https://youtube.com/watch?v=abc")
        await orchestrator.attach_analysis(session.session_id, "cam-finished")
        await asyncio.sleep(0.1)
        assert session.analysis_job_ids == []

    asyncio.run(run())


def test_ingest_http_mpegts_concurrent_posts_both_pump_bytes(monkeypatch) -> None:
    monkeypatch.setattr(
        "cortex.orchestrator.ingest_handler.mpegts_contains_decodable_keyframe",
        lambda payload: True,
    )
    orchestrator, _manager, bridge = make_orchestrator()

    class FakeRequest:
        def __init__(self, chunks):
            self._chunks = list(chunks)

        async def stream(self):
            for chunk in self._chunks:
                yield chunk

    async def run():
        from cortex.orchestrator.camera_registry import get_registry

        await orchestrator.ingest_http_mpegts("cam-1", FakeRequest([b"\x47" * 188]))
        assert bridge.is_attached("ingest:cam-1")
        owner = get_registry().get_owner("cam-1")
        assert owner is not None
        assert owner.runtime.media_buffer is not None
        total, _, _ = owner.runtime.media_buffer.snapshot()
        assert total == 188

        await orchestrator.ingest_http_mpegts("cam-1", FakeRequest([b"\x47" * 376]))
        assert bridge.is_attached("ingest:cam-1")
        total, _, _ = owner.runtime.media_buffer.snapshot()
        assert total >= 188

    asyncio.run(run())


def test_ingest_http_mpegts_attaches_analysis_once_per_camera(monkeypatch) -> None:
    monkeypatch.setattr(
        "cortex.orchestrator.ingest_handler.mpegts_contains_decodable_keyframe",
        lambda payload: True,
    )
    orchestrator, _manager, bridge = make_orchestrator()

    class FakeRequest:
        def __init__(self, chunks):
            self._chunks = list(chunks)

        async def stream(self):
            for chunk in self._chunks:
                yield chunk

    async def run():
        await orchestrator.ingest_http_mpegts("cam-2", FakeRequest([b"\x47" * 188]))
        assert bridge.has_session_camera("ingest:cam-2")
        assert bridge.get_camera_id_for_session("ingest:cam-2") == "cam-2"

        await orchestrator.ingest_http_mpegts("cam-2", FakeRequest([b"\x47" * 188]))
        assert bridge.get_camera_id_for_session("ingest:cam-2") == "cam-2"

    asyncio.run(run())


def test_ingest_http_mpegts_idle_reaper_stops_analysis(monkeypatch) -> None:
    monkeypatch.setattr(
        "cortex.orchestrator.ingest_handler.mpegts_contains_decodable_keyframe",
        lambda payload: True,
    )
    orchestrator, _manager, _bridge = make_orchestrator(
        stream_ingest_camera_idle_seconds=0.05,
    )

    class FakeRequest:
        async def stream(self):
            yield b"\x47" * 188

    async def run():
        await orchestrator.ingest_http_mpegts("cam-reap", FakeRequest())
        from cortex.orchestrator.camera_registry import get_registry

        owner = get_registry().get_owner("cam-reap")
        assert owner is not None
        await asyncio.sleep(0.15)
        owner = get_registry().get_owner("cam-reap")
        assert owner is None

    asyncio.run(run())


def test_ingest_http_mpegts_pumps_bytes_into_camera_buffer(monkeypatch) -> None:
    monkeypatch.setattr(
        "cortex.orchestrator.ingest_handler.mpegts_contains_decodable_keyframe",
        lambda payload: True,
    )
    orchestrator, _manager, _bridge = make_orchestrator()

    class FakeRequest:
        async def stream(self):
            yield b"\x47" * 188

    async def run():
        from cortex.orchestrator.camera_registry import get_registry

        await orchestrator.ingest_http_mpegts("cam-2", FakeRequest())
        owner = get_registry().get_owner("cam-2")
        assert owner is not None
        total, _, _ = owner.runtime.media_buffer.snapshot()
        assert total == 188

    asyncio.run(run())


def test_ingest_http_mpegts_logs_camera_acceptance(monkeypatch, caplog) -> None:
    monkeypatch.setattr(
        "cortex.orchestrator.ingest_handler.mpegts_contains_decodable_keyframe",
        lambda payload: True,
    )
    orchestrator, _manager, _bridge = make_orchestrator()

    class FakeRequest:
        async def stream(self):
            yield b"\x47" * 188

    with caplog.at_level(logging.INFO, logger="cortex.orchestrator.camera_registry"):
        asyncio.run(orchestrator.ingest_http_mpegts("cam-log", FakeRequest()))

    assert "Created owner for camera_id=cam-log" in caplog.text


def test_shutdown_stops_all_sessions(monkeypatch) -> None:
    orchestrator, manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    async def run():
        await orchestrator.create_session("https://youtube.com/watch?v=abc")
        await orchestrator.shutdown()
        assert manager.session_count() == 0

    asyncio.run(run())


def test_shutdown_stops_sessions_concurrently(monkeypatch) -> None:
    orchestrator, manager, _bridge = make_orchestrator(
        stream_shutdown_timeout_seconds=1.0
    )

    class SlowStopProvider(FakeProvider):
        async def stop(self):
            await asyncio.sleep(0.05)
            await super().stop()

    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", SlowStopProvider
    )

    async def run():
        await orchestrator.create_session("https://youtube.com/watch?v=one")
        await orchestrator.create_session("https://youtube.com/watch?v=two")
        started = asyncio.get_running_loop().time()
        await orchestrator.shutdown()
        elapsed = asyncio.get_running_loop().time() - started
        assert elapsed < 0.09

    asyncio.run(run())


def test_restart_reaps_stale_owners_without_duplicates(monkeypatch) -> None:
    from cortex.orchestrator.camera_registry import get_registry

    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    # Phase 1: simulate a "previous run" that left owners in the registry.
    orchestrator, _manager, _bridge = make_orchestrator()
    orchestrator.ensure_camera_owner("cam-a", "rtsp://camera-a/live")
    orchestrator.ensure_camera_owner("cam-b", "rtsp://camera-b/live")
    registry = get_registry()
    assert registry.owner_count() == 2

    # Phase 2: startup() should reap all stale owners, giving a clean slate.
    asyncio.run(orchestrator.startup())
    assert registry.owner_count() == 0

    # Phase 3: re-register the same cameras — no duplicates, no collisions.
    owner_a = orchestrator.ensure_camera_owner("cam-a", "rtsp://camera-a/live")
    owner_b = orchestrator.ensure_camera_owner("cam-b", "rtsp://camera-b/live")
    assert registry.owner_count() == 2
    assert registry.get_owner("cam-a") is owner_a
    assert registry.get_owner("cam-b") is owner_b

    # Phase 4: acquiring the same camera_id again reuses the owner.
    reused = orchestrator.ensure_camera_owner(
        "cam-a",
        "rtsp://camera-a/live",
        media_buffer=owner_a.runtime.media_buffer,
    )
    assert reused is owner_a
    assert registry.owner_count() == 2


def test_reap_stale_owners_removes_dead_tasks_only() -> None:
    import asyncio

    from cortex.orchestrator.camera_registry import (
        CameraPipelineRegistry,
        reset_registry,
    )

    reset_registry()
    registry = CameraPipelineRegistry()

    registry.acquire("cam-stale", "rtsp://stale/live", pipeline=None, media_buffer=None)
    registry.acquire("cam-done", "rtsp://done/live", pipeline=None, media_buffer=None)

    loop = asyncio.new_event_loop()
    task = loop.create_task(asyncio.sleep(0))
    loop.run_until_complete(task)
    registry.get_owner("cam-done").runtime.ingest_task = task
    loop.close()

    registry.acquire(
        "cam-active", "rtsp://active/live", pipeline=None, media_buffer=None
    )
    registry.add_subscriber("cam-active", "sess-1")

    reaped = registry.reap_stale_owners()
    assert sorted(reaped) == ["cam-done", "cam-stale"]
    assert registry.owner_count() == 1
    assert registry.get_owner("cam-active") is not None


def test_reap_owner_targeted() -> None:
    from cortex.orchestrator.camera_registry import (
        CameraPipelineRegistry,
        reset_registry,
    )

    reset_registry()
    registry = CameraPipelineRegistry()
    registry.acquire("cam-x", "rtsp://x/live", pipeline=None, media_buffer=None)
    registry.acquire("cam-y", "rtsp://y/live", pipeline=None, media_buffer=None)

    assert registry.reap_owner("cam-x") is True
    assert registry.get_owner("cam-x") is None
    assert registry.owner_count() == 1

    assert registry.reap_owner("nonexistent") is False
    assert registry.owner_count() == 1


# ---------------------------------------------------------------------------
# Stream deduplication tests
# ---------------------------------------------------------------------------


def test_create_session_dedup_shares_buffer_and_provider(monkeypatch) -> None:
    """Two sessions for the same YouTube URL share one provider + buffer."""
    from cortex.orchestrator.camera_registry import get_registry

    orchestrator, manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    async def run():
        s1 = await orchestrator.create_session("https://youtube.com/watch?v=abc")
        s2 = await orchestrator.create_session("https://youtube.com/watch?v=abc")

        assert s1.media_buffer is s2.media_buffer
        assert s1.provider_handle is s2.provider_handle
        assert s1.state == SessionState.ACTIVE
        assert s2.state == SessionState.ACTIVE

        registry = get_registry()
        owner = registry.get_owner("youtube:abc")
        assert owner is not None
        assert owner.subscribers == [s1.session_id, s2.session_id]

    asyncio.run(run())


def test_create_session_different_urls_get_separate_providers(
    monkeypatch,
) -> None:
    """Sessions for different URLs get independent providers + buffers."""
    from cortex.orchestrator.camera_registry import get_registry

    orchestrator, manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.RTSPProvider", FakeProvider
    )

    async def run():
        s1 = await orchestrator.create_session("https://youtube.com/watch?v=aaa")
        s2 = await orchestrator.create_session("rtsp://camera.example/live")

        assert s1.media_buffer is not s2.media_buffer
        assert s1.provider_handle is not s2.provider_handle
        assert manager.session_count() == 2

        registry = get_registry()
        assert registry.owner_count() == 2

    asyncio.run(run())


def test_stop_session_last_subscriber_stops_provider(monkeypatch) -> None:
    """Stopping the last subscriber stops the shared provider."""
    from cortex.orchestrator.camera_registry import get_registry

    orchestrator, manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    async def run():
        s1 = await orchestrator.create_session("https://youtube.com/watch?v=abc")
        s2 = await orchestrator.create_session("https://youtube.com/watch?v=abc")
        provider = s1.provider_handle
        assert not provider.stopped

        await orchestrator.stop_session(s1.session_id)
        assert not provider.stopped
        assert s2.state == SessionState.ACTIVE

        await orchestrator.stop_session(s2.session_id)
        assert provider.stopped

        registry = get_registry()
        assert registry.get_owner("youtube:abc") is None

    asyncio.run(run())


def test_stop_session_non_last_preserves_provider(monkeypatch) -> None:
    """Stopping a non-last subscriber does NOT stop the shared provider."""
    orchestrator, manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    async def run():
        s1 = await orchestrator.create_session("https://youtube.com/watch?v=abc")
        s2 = await orchestrator.create_session("https://youtube.com/watch?v=abc")
        provider = s1.provider_handle

        await orchestrator.stop_session(s1.session_id)
        assert not provider.stopped
        assert s2.state == SessionState.ACTIVE

    asyncio.run(run())


def test_create_session_dedup_with_explicit_camera_id(monkeypatch) -> None:
    """First session uses explicit camera_id, second dedupes via source."""
    from cortex.orchestrator.camera_registry import get_registry

    orchestrator, manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    async def run():
        s1 = await orchestrator.create_session(
            "https://youtube.com/watch?v=xyz", camera_id="my-cam"
        )
        s2 = await orchestrator.create_session("https://youtube.com/watch?v=xyz")

        assert s1.media_buffer is s2.media_buffer
        assert s1.provider_handle is s2.provider_handle

        registry = get_registry()
        owner = registry.find_owner_by_normalized_source("youtube:xyz")
        assert owner is not None
        assert owner.camera_id == "my-cam"

    asyncio.run(run())


def test_create_session_rtsp_dedup(monkeypatch) -> None:
    """RTSP streams also deduplicate by normalized source."""
    from cortex.orchestrator.camera_registry import get_registry

    orchestrator, manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.RTSPProvider", FakeProvider
    )

    async def run():
        s1 = await orchestrator.create_session("rtsp://cam.example/live")
        s2 = await orchestrator.create_session("rtsp://cam.example/live")

        assert s1.media_buffer is s2.media_buffer
        assert s1.provider_handle is s2.provider_handle

        registry = get_registry()
        owner = registry.find_owner_by_normalized_source("rtsp://cam.example/live")
        assert owner is not None
        assert len(owner.subscribers) == 2

    asyncio.run(run())


def test_create_session_provider_failure_reaps_owner(monkeypatch) -> None:
    """When the provider fails to start, the owner is reaped."""

    class ExplodingProvider(FakeProvider):
        async def start(self):
            self.started = True
            raise RuntimeError("start failed")

        async def stop(self):
            self.stopped = True

    orchestrator, manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider",
        ExplodingProvider,
    )

    async def run():
        from cortex.orchestrator.camera_registry import get_registry

        with pytest.raises(RuntimeError):
            await orchestrator.create_session("https://youtube.com/watch?v=fail")

        registry = get_registry()
        assert registry.find_owner_by_normalized_source("youtube:fail") is None
        assert manager.session_count() == 0

    asyncio.run(run())


def test_manager_create_session_with_external_buffer() -> None:
    """StreamManager.create_session accepts a pre-built MediaBuffer."""
    settings = StreamSettings(stream_max_streams=10)
    manager = StreamManager(settings)
    buf = MediaBuffer(max_seconds=30, max_bytes=1024, frame_width=640, frame_height=480)

    session = manager.create_session("rtsp://x", ProviderType.RTSP, media_buffer=buf)
    assert session.media_buffer is buf


def test_manager_create_session_without_buffer_creates_default() -> None:
    """StreamManager.create_session creates a buffer when none is passed."""
    settings = StreamSettings(stream_max_streams=10)
    manager = StreamManager(settings)

    session = manager.create_session("rtsp://x", ProviderType.RTSP)
    assert session.media_buffer is not None


def test_registry_find_owner_by_normalized_source() -> None:
    """find_owner_by_normalized_source returns the correct owner."""
    from cortex.orchestrator.camera_registry import (
        CameraPipelineRegistry,
        reset_registry,
    )

    reset_registry()
    registry = CameraPipelineRegistry()
    registry.acquire("cam-1", "rtsp://a/live", pipeline=None, media_buffer=None)

    found = registry.find_owner_by_normalized_source("rtsp://a/live")
    assert found is not None
    assert found.camera_id == "cam-1"

    assert registry.find_owner_by_normalized_source("rtsp://nonexistent/live") is None


def test_five_sessions_same_url_single_provider(monkeypatch) -> None:
    """Reproduces the original bug: 5 sessions for same URL, only 1 provider."""
    from cortex.orchestrator.camera_registry import get_registry

    orchestrator, manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    async def run():
        sessions = []
        for _ in range(5):
            s = await orchestrator.create_session(
                "https://youtube.com/watch?v=rnXIjl_Rzy4"
            )
            sessions.append(s)

        provider = sessions[0].provider_handle
        for s in sessions:
            assert s.provider_handle is provider
            assert s.media_buffer is sessions[0].media_buffer
            assert s.state == SessionState.ACTIVE

        registry = get_registry()
        owner = registry.get_owner("youtube:rnXIjl_Rzy4")
        assert owner is not None
        assert len(owner.subscribers) == 5

        for s in sessions[:-1]:
            await orchestrator.stop_session(s.session_id)
            assert not provider.stopped

        await orchestrator.stop_session(sessions[-1].session_id)
        assert provider.stopped

    asyncio.run(run())


def test_extract_youtube_video_id() -> None:
    from cortex.stream.providers.detector import ProviderDetector

    extract = ProviderDetector.extract_youtube_video_id

    # Standard watch URL
    assert extract("https://www.youtube.com/watch?v=abc123_xyz") == "abc123_xyz"
    assert extract("https://youtube.com/watch?v=abc123_xyz&t=42") == "abc123_xyz"

    # Short URL
    assert extract("https://youtu.be/abc123_xyz") == "abc123_xyz"
    assert extract("https://youtu.be/abc123_xyz?t=42") == "abc123_xyz"

    # Embed URL
    assert extract("https://www.youtube.com/embed/abc123_xyz") == "abc123_xyz"
    assert extract("https://youtube.com/embed/abc123_xyz?autoplay=1") == "abc123_xyz"

    # Live URL
    assert extract("https://www.youtube.com/live/abc123_xyz") == "abc123_xyz"
    assert extract("https://youtube.com/live/abc123_xyz?feature=share") == "abc123_xyz"

    # Invalid URLs
    assert extract("https://vimeo.com/12345") is None
    assert extract("https://www.youtube.com/otherpage") is None
    assert extract("https://youtube.com/watch?other_param=123") is None


def test_build_owner_source_spec() -> None:
    from cortex.stream.providers.detector import ProviderDetector

    # Earthcam
    spec = ProviderDetector.build_owner_spec("earthcam://timessquare/")
    assert spec.provider == "earthcam"
    assert spec.normalized_source == "earthcam://timessquare"
    assert spec.provider_data == {"earthcam_key": "timessquare"}

    # YouTube
    spec = ProviderDetector.build_owner_spec("https://youtu.be/test_id")
    assert spec.provider == "youtube"
    assert spec.normalized_source == "youtube:test_id"
    assert spec.provider_data == {"youtube_id": "test_id"}

    # RTSP
    spec = ProviderDetector.build_owner_spec("rtsp://a.com/live/")
    assert spec.provider == "rtsp"
    assert spec.normalized_source == "rtsp://a.com/live"
    assert spec.provider_data == {"rtsp_url": "rtsp://a.com/live/"}

    # HLS (HTTP)
    spec = ProviderDetector.build_owner_spec("https://b.com/stream.m3u8/")
    assert spec.provider == "hls"
    assert spec.normalized_source == "https://b.com/stream.m3u8"
    assert spec.provider_data == {"hls_url": "https://b.com/stream.m3u8/"}

    # Generic
    spec = ProviderDetector.build_owner_spec("other://abc/")
    assert spec.provider == "generic"
    assert spec.normalized_source == "other://abc"
    assert spec.provider_data is None or spec.provider_data == {}


@pytest.mark.parametrize(
    ("url", "expected_type"),
    [
        ("https://www.youtube.com/watch?v=abc123_xyz", ProviderType.YOUTUBE),
        ("rtsp://camera.example/live/", ProviderType.RTSP),
        ("earthcam://timessquare/", ProviderType.HTTP_MPEGTS),
        ("https://b.com/stream.m3u8/", ProviderType.HTTP_MPEGTS),
    ],
)
def test_detect_provider_types(url: str, expected_type: ProviderType) -> None:
    from cortex.stream.providers.detector import ProviderDetector

    assert ProviderDetector.detect(url) == expected_type


def test_detect_and_build_owner_spec_stay_in_sync() -> None:
    from cortex.stream.providers.detector import ProviderDetector
    from cortex.stream.exceptions import StreamResolutionError

    cases = [
        ("https://www.youtube.com/watch?v=abc123_xyz", ProviderType.YOUTUBE, "youtube"),
        ("rtsp://camera.example/live/", ProviderType.RTSP, "rtsp"),
        ("earthcam://timessquare/", ProviderType.HTTP_MPEGTS, "earthcam"),
        ("https://b.com/stream.m3u8/", ProviderType.HTTP_MPEGTS, "hls"),
    ]

    for url, expected_type, expected_provider in cases:
        assert ProviderDetector.detect(url) == expected_type
        assert ProviderDetector.build_owner_spec(url).provider == expected_provider

    with pytest.raises(StreamResolutionError):
        ProviderDetector.detect("other://abc/")


def test_autostart_enabled_cameras_suppresses_exceptions(monkeypatch, caplog) -> None:
    orchestrator, manager, bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.RTSPProvider", FakeProvider
    )

    successful_camera_ids: list[str] = []
    original_create_session = orchestrator.create_session

    async def tracked_create_session(*args, **kwargs):
        camera_id = kwargs.get("camera_id")
        if camera_id == "cam-fail":
            raise RuntimeError(f"SourceCollisionError-like failure for {camera_id}")
        session = await original_create_session(*args, **kwargs)
        if camera_id:
            successful_camera_ids.append(camera_id)
        return session

    monkeypatch.setattr(orchestrator, "create_session", tracked_create_session)

    cameras = [
        {"id": "cam-1", "source_url": "rtsp://example/live1", "enabled": True},
        {"id": "cam-fail", "source_url": "rtsp://example/live2", "enabled": True},
        {"id": "cam-2", "source_url": "rtsp://example/live3", "enabled": True},
    ]

    async def run():
        with caplog.at_level(logging.WARNING):
            started = await orchestrator.autostart_enabled_cameras(cameras)

            assert started == 2
            assert successful_camera_ids == ["cam-1", "cam-2"]

            assert "Auto-start failed for cam-fail" in caplog.text

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Stream cap tests (session-count → stream-count refactor)
# ---------------------------------------------------------------------------


def test_many_sessions_same_url_never_hit_stream_cap(monkeypatch) -> None:
    """Many sessions on the same URL share one stream and never hit the cap.

    Even with stream_max_streams=3, creating 10 sessions for the same
    RTSP URL should all succeed because they reuse the single provider.
    """
    from cortex.orchestrator.camera_registry import get_registry

    orchestrator, _manager, _bridge = make_orchestrator(stream_max_streams=3)
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.RTSPProvider", FakeProvider
    )

    async def run():
        url = "rtsp://camera.example/live"
        sessions = []
        for _ in range(10):
            s = await orchestrator.create_session(url)
            sessions.append(s)

        # All 10 sessions succeed — they share 1 stream/owner
        assert len(sessions) == 10
        provider = sessions[0].provider_handle
        buf = sessions[0].media_buffer
        for s in sessions:
            assert s.provider_handle is provider
            assert s.media_buffer is buf
            assert s.state == SessionState.ACTIVE

        registry = get_registry()
        assert registry.owner_count() == 1

    asyncio.run(run())


def test_stream_cap_rejects_new_unique_source(monkeypatch) -> None:
    """When the stream cap is full, a new unique source raises MaxStreamsReached.

    With stream_max_streams=2, two different URLs succeed. A third unique
    URL should be rejected with MaxStreamsReached.
    """
    orchestrator, _manager, _bridge = make_orchestrator(stream_max_streams=2)
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.RTSPProvider", FakeProvider
    )
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    async def run():
        from cortex.orchestrator.camera_registry import get_registry

        s1 = await orchestrator.create_session("rtsp://camera-1.example/live")
        s2 = await orchestrator.create_session("rtsp://camera-2.example/live")
        assert s1.state == SessionState.ACTIVE
        assert s2.state == SessionState.ACTIVE

        with pytest.raises(MaxStreamsReached):
            await orchestrator.create_session("rtsp://camera-3.example/live")

        # First two sessions are still active
        assert s1.state == SessionState.ACTIVE
        assert s2.state == SessionState.ACTIVE

        registry = get_registry()
        assert registry.owner_count() == 2

    asyncio.run(run())


def test_session_on_existing_url_succeeds_at_stream_cap(monkeypatch) -> None:
    """A session for an already-streaming URL succeeds even at the stream cap.

    This is the key dedup + cap interaction: with stream_max_streams=2 and
    two unique URLs streaming, creating another session for URL #1 should
    succeed because it reuses the existing provider (dedup), not adding a
    new stream.
    """
    from cortex.orchestrator.camera_registry import get_registry

    orchestrator, _manager, _bridge = make_orchestrator(stream_max_streams=2)
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.RTSPProvider", FakeProvider
    )

    async def run():
        url_1 = "rtsp://camera-1.example/live"
        url_2 = "rtsp://camera-2.example/live"

        s1 = await orchestrator.create_session(url_1)
        s2 = await orchestrator.create_session(url_2)
        assert s1.state == SessionState.ACTIVE
        assert s2.state == SessionState.ACTIVE

        # Cap is full (2 unique streams), but same URL dedupes
        s3 = await orchestrator.create_session(url_1)
        assert s3.state == SessionState.ACTIVE
        assert s3.provider_handle is s1.provider_handle
        assert s3.media_buffer is s1.media_buffer

        # Still only 2 unique owners
        registry = get_registry()
        assert registry.owner_count() == 2

    asyncio.run(run())
