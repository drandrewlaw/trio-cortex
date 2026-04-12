from __future__ import annotations

import asyncio

from cortex.orchestrator.camera_registry import get_registry, reset_registry
from cortex.orchestrator.stream_orchestrator import StreamOrchestrator
from cortex.stream.config import StreamSettings
from cortex.stream.manager import StreamManager
from cortex.stream.types import ProviderType, SessionState


class FakeProvider:
    _instances: list[FakeProvider] = []
    _start_count: int = 0

    def __init__(self, source_url, media_buffer, settings):
        self.source_url = source_url
        self.media_buffer = media_buffer
        self.settings = settings
        self.started = False
        self.stopped = False
        FakeProvider._instances.append(self)

    async def start(self):
        self.started = True
        FakeProvider._start_count += 1

    async def stop(self):
        self.stopped = True

    def is_connected(self):
        return self.started and not self.stopped

    @classmethod
    def reset(cls):
        cls._instances.clear()
        cls._start_count = 0


class FakeHttpProvider:
    _instances: list[FakeHttpProvider] = []
    _start_count: int = 0

    def __init__(
        self, source_url, media_buffer, settings=None, proxy_config=None, headers=None
    ):
        self.source_url = source_url
        self.media_buffer = media_buffer
        self.proxy_config = proxy_config
        self.headers = headers
        self.started = False
        self.stopped = False
        FakeHttpProvider._instances.append(self)

    async def start(self):
        self.started = True
        FakeHttpProvider._start_count += 1

    async def stop(self):
        self.stopped = True

    def is_connected(self):
        return self.started and not self.stopped

    @classmethod
    def reset(cls):
        cls._instances.clear()
        cls._start_count = 0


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


def make_orchestrator(
    **settings_overrides,
) -> tuple[StreamOrchestrator, StreamManager, FakeBridge]:
    reset_registry()
    settings = StreamSettings(stream_max_streams=20, **settings_overrides)
    manager = StreamManager(settings)
    bridge = FakeBridge()
    return StreamOrchestrator(manager, bridge, settings), manager, bridge


def test_e2e_five_users_same_youtube_url_single_provider(monkeypatch) -> None:
    FakeProvider.reset()
    orchestrator, _manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    async def run():
        url = "https://youtube.com/watch?v=rnXIjl_Rzy4"
        sessions = []
        for _ in range(5):
            s = await orchestrator.create_session(url)
            sessions.append(s)

        provider = sessions[0].provider_handle
        buf = sessions[0].media_buffer
        for s in sessions:
            assert s.provider_handle is provider
            assert s.media_buffer is buf
            assert s.state == SessionState.ACTIVE

        registry = get_registry()
        owner = registry.get_owner("youtube:rnXIjl_Rzy4")
        assert owner is not None
        assert len(owner.subscribers) == 5

        assert len(FakeProvider._instances) == 1
        assert FakeProvider._start_count == 1

        for s in sessions[:-1]:
            await orchestrator.stop_session(s.session_id)
            assert not provider.stopped, (
                "Provider should stay running with remaining subscribers"
            )

        assert registry.get_owner("youtube:rnXIjl_Rzy4") is not None

        await orchestrator.stop_session(sessions[-1].session_id)
        assert provider.stopped
        assert registry.get_owner("youtube:rnXIjl_Rzy4") is None

    asyncio.run(run())


def test_e2e_same_url_hls_dedup(monkeypatch) -> None:
    FakeHttpProvider.reset()
    orchestrator, _manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.HLSResolverProvider",
        FakeHttpProvider,
    )

    async def run():
        url = "https://cdn.example.com/live/stream.m3u8"
        sessions = []
        for _ in range(3):
            s = await orchestrator.create_session(url, provider_type=ProviderType.RTSP)
            sessions.append(s)

        provider = sessions[0].provider_handle
        buf = sessions[0].media_buffer
        for s in sessions:
            assert s.provider_handle is provider
            assert s.media_buffer is buf
            assert s.state == SessionState.ACTIVE

        assert len(FakeHttpProvider._instances) == 1
        assert FakeHttpProvider._start_count == 1

        registry = get_registry()
        normalized = "https://cdn.example.com/live/stream.m3u8"
        owner = registry.find_owner_by_normalized_source(normalized)
        assert owner is not None
        assert len(owner.subscribers) == 3

    asyncio.run(run())


def test_e2e_mixed_same_and_different_urls(monkeypatch) -> None:
    FakeProvider.reset()
    orchestrator, _manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    async def run():
        url_abc = "https://youtube.com/watch?v=abc"
        url_xyz = "https://youtube.com/watch?v=xyz"

        s_abc = [await orchestrator.create_session(url_abc) for _ in range(2)]
        s_xyz = [await orchestrator.create_session(url_xyz) for _ in range(2)]
        s_abc_more = [await orchestrator.create_session(url_abc) for _ in range(2)]
        all_abc = s_abc + s_abc_more

        provider_abc = s_abc[0].provider_handle
        provider_xyz = s_xyz[0].provider_handle
        assert provider_abc is not provider_xyz

        for s in all_abc:
            assert s.provider_handle is provider_abc
            assert s.media_buffer is s_abc[0].media_buffer
        for s in s_xyz:
            assert s.provider_handle is provider_xyz
            assert s.media_buffer is s_xyz[0].media_buffer

        assert len(FakeProvider._instances) == 2

        registry = get_registry()
        assert registry.owner_count() == 2

        for s in all_abc:
            await orchestrator.stop_session(s.session_id)
        assert provider_abc.stopped
        assert not provider_xyz.stopped
        assert registry.get_owner("youtube:abc") is None
        assert registry.get_owner("youtube:xyz") is not None

        for s in s_xyz:
            await orchestrator.stop_session(s.session_id)
        assert provider_xyz.stopped

    asyncio.run(run())


def test_e2e_concurrent_requests_same_url(monkeypatch) -> None:
    FakeProvider.reset()
    orchestrator, _manager, _bridge = make_orchestrator()
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider", FakeProvider
    )

    async def run():
        url = "https://youtube.com/watch?v=conc"
        sessions = await asyncio.gather(
            *(orchestrator.create_session(url) for _ in range(5))
        )

        provider = sessions[0].provider_handle
        buf = sessions[0].media_buffer
        for s in sessions:
            assert s.provider_handle is provider
            assert s.media_buffer is buf
            assert s.state == SessionState.ACTIVE

        assert len(FakeProvider._instances) == 1
        assert FakeProvider._start_count == 1

        registry = get_registry()
        owner = registry.get_owner("youtube:conc")
        assert owner is not None
        assert len(owner.subscribers) == 5

    asyncio.run(run())
