from __future__ import annotations

import asyncio
import logging

import pytest

from cortex.orchestrator.stream_orchestrator import StreamOrchestrator
from cortex.stream.config import StreamSettings
from cortex.stream.manager import StreamManager
from cortex.stream.types import ProviderType, SessionState


class FakeBridge:
    def __init__(self):
        self.attached = []
        self.detached = []

    async def attach(self, session, camera_id=None, on_complete=None):
        self.attached.append((session.session_id, camera_id))
        if on_complete is not None:
            self.on_complete = on_complete
        return session.session_id

    async def detach(self, session_id):
        self.detached.append(session_id)

    def is_attached(self, session_id):
        return (
            session_id in {sid for sid, _ in self.attached}
            and session_id not in self.detached
        )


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


def make_orchestrator(
    **settings_overrides,
) -> tuple[StreamOrchestrator, StreamManager, FakeBridge]:
    settings = StreamSettings(stream_max_sessions=10, **settings_overrides)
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


def test_create_whip_session_delegates_to_lifecycle(monkeypatch) -> None:
    orchestrator, manager, _bridge = make_orchestrator()
    session = manager.create_session(
        "webrtc://sess", ProviderType.WEBRTC, session_id="sess"
    )

    async def fake_create(sdp_offer, stream_manager, settings):
        del sdp_offer, settings
        assert stream_manager is manager
        return "sess", "answer"

    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.create_whip_peer_session", fake_create
    )

    async def run():
        returned_session, answer = await orchestrator.create_whip_session("offer")
        assert returned_session is session
        assert answer == "answer"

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
        "cortex.orchestrator.analysis_bridge.AnalysisBridge._create_pipeline",
        staticmethod(lambda cid: FakePipeline(cid, cid)),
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


def test_ingest_http_mpegts_rejects_duplicate_camera(monkeypatch) -> None:
    orchestrator, _manager, _bridge = make_orchestrator()

    class FakeIngestProvider(FakeProvider):
        def __init__(
            self,
            request,
            media_buffer,
            on_first_payload=None,
            idle_timeout_seconds=15.0,
        ):
            del request
            del idle_timeout_seconds
            super().__init__("ingest://cam-1", media_buffer, None)
            self._on_first_payload = on_first_payload

        async def start(self):
            self.started = True
            if self._on_first_payload is not None:
                self._on_first_payload()

        async def wait(self):
            await asyncio.sleep(0.01)

    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.HttpMpegtsIngestProvider",
        FakeIngestProvider,
    )

    class FakeRequest:
        async def stream(self):
            yield b"\x47" * 188

    async def run():
        first = asyncio.create_task(
            orchestrator.ingest_http_mpegts("cam-1", FakeRequest())
        )
        await asyncio.sleep(0)
        with pytest.raises(Exception, match="active ingest"):
            await orchestrator.ingest_http_mpegts("cam-1", FakeRequest())
        await first

    asyncio.run(run())


def test_ingest_http_mpegts_attaches_and_detaches_analysis(monkeypatch) -> None:
    orchestrator, manager, bridge = make_orchestrator()

    class FakeIngestProvider(FakeProvider):
        def __init__(
            self,
            request,
            media_buffer,
            on_first_payload=None,
            idle_timeout_seconds=15.0,
        ):
            del request
            del idle_timeout_seconds
            super().__init__("ingest://cam-2", media_buffer, None)
            self._on_first_payload = on_first_payload

        async def start(self):
            self.started = True
            if self._on_first_payload is not None:
                self._on_first_payload()

        async def wait(self):
            return None

    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.HttpMpegtsIngestProvider",
        FakeIngestProvider,
    )

    class FakeRequest:
        async def stream(self):
            yield b"\x47" * 188

    async def run():
        await orchestrator.ingest_http_mpegts("cam-2", FakeRequest())
        sessions = manager.list_sessions()
        assert sessions[0].metadata["camera_id"] == "cam-2"
        assert bridge.attached == [(sessions[0].session_id, "cam-2")]
        assert bridge.detached == [sessions[0].session_id]
        assert sessions[0].state == SessionState.CLOSED

    asyncio.run(run())


def test_ingest_http_mpegts_logs_session_activation_and_close(
    monkeypatch, caplog
) -> None:
    orchestrator, manager, _bridge = make_orchestrator()

    class FakeIngestProvider(FakeProvider):
        def __init__(
            self,
            request,
            media_buffer,
            on_first_payload=None,
            idle_timeout_seconds=15.0,
        ):
            del request
            del idle_timeout_seconds
            super().__init__("ingest://cam-log", media_buffer, None)
            self._on_first_payload = on_first_payload

        async def start(self):
            self.started = True
            if self._on_first_payload is not None:
                self._on_first_payload()

        async def wait(self):
            return None

    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.HttpMpegtsIngestProvider",
        FakeIngestProvider,
    )

    class FakeRequest:
        async def stream(self):
            yield b"\x47" * 188

    with caplog.at_level(
        logging.INFO, logger="cortex.orchestrator.stream_orchestrator"
    ):
        asyncio.run(orchestrator.ingest_http_mpegts("cam-log", FakeRequest()))

    session = manager.list_sessions()[0]
    assert (
        f"Created HTTP MPEG-TS ingest session {session.session_id} for camera cam-log"
        in caplog.text
    )
    assert (
        f"Closed HTTP MPEG-TS ingest session {session.session_id} for camera cam-log"
        in caplog.text
    )


def test_startup_no_longer_initializes_whip_runtime(monkeypatch) -> None:
    orchestrator, _manager, _bridge = make_orchestrator()
    called = {"patch": 0, "reaper": 0}

    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.apply_decoder_bypass",
        lambda: called.__setitem__("patch", called["patch"] + 1),
    )

    async def fake_reaper(stream_manager, settings):
        del stream_manager, settings
        called["reaper"] += 1

    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.start_orphan_reaper", fake_reaper
    )

    asyncio.run(orchestrator.startup())
    assert called == {"patch": 0, "reaper": 0}


def test_shutdown_stops_all_sessions(monkeypatch) -> None:
    orchestrator, manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    async def fake_shutdown(stream_manager):
        assert stream_manager is manager

    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.shutdown_all_sessions", fake_shutdown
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

    async def fake_shutdown(stream_manager):
        assert stream_manager is manager

    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.shutdown_all_sessions", fake_shutdown
    )

    async def run():
        await orchestrator.create_session("https://youtube.com/watch?v=one")
        await orchestrator.create_session("https://youtube.com/watch?v=two")
        started = asyncio.get_running_loop().time()
        await orchestrator.shutdown()
        elapsed = asyncio.get_running_loop().time() - started
        assert elapsed < 0.09

    asyncio.run(run())
