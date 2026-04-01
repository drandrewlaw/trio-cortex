from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from prometheus_client import REGISTRY

from cortex.stream.config import StreamSettings
from cortex.stream.exceptions import MaxSessionsReached, WHIPNegotiationError
from cortex.stream.manager import StreamManager
from cortex.stream.metrics import reset_stream_metrics_for_tests
from cortex.stream.types import ProviderType
from cortex.stream.whip import lifecycle
from cortex.stream.whip.session import WhipPeerSession, _whip_sessions


class FakeDescription:
    def __init__(self, sdp: str, type: str):
        self.sdp = sdp
        self.type = type


class FakePeerConnection:
    def __init__(self, configuration=None):
        self.configuration = configuration
        self.connectionState = "new"
        self.iceGatheringState = "complete"
        self.localDescription = None
        self._handlers = {}

    def on(self, event_name: str):
        def decorator(fn):
            self._handlers[event_name] = fn
            return fn

        return decorator

    def getTransceivers(self):
        return []

    async def setRemoteDescription(self, description):
        self.remote_description = description

    async def createAnswer(self):
        return FakeDescription("answer-sdp", "answer")

    async def setLocalDescription(self, description):
        self.localDescription = description

    async def close(self):
        self.connectionState = "closed"


@pytest.fixture(autouse=True)
def reset_state():
    reset_stream_metrics_for_tests()
    asyncio.run(lifecycle.reset_webrtc_state())
    yield
    reset_stream_metrics_for_tests()
    asyncio.run(lifecycle.reset_webrtc_state())


@pytest.fixture
def settings() -> StreamSettings:
    return StreamSettings(webrtc_max_sessions=1, stream_max_sessions=5)


@pytest.fixture
def manager(settings: StreamSettings) -> StreamManager:
    return StreamManager(settings)


@pytest.fixture
def fake_aiortc(monkeypatch):
    monkeypatch.setattr(
        lifecycle,
        "_import_aiortc",
        lambda: SimpleNamespace(
            RTCPeerConnection=FakePeerConnection,
            RTCSessionDescription=FakeDescription,
        ),
    )
    monkeypatch.setattr(lifecycle, "apply_decoder_bypass", lambda: None)
    monkeypatch.setattr(lifecycle, "_build_rtc_configuration", lambda: object())
    monkeypatch.setattr(lifecycle, "_add_preferred_transceivers", lambda pc, offer: None)

    async def fake_wait(pc):
        return None

    monkeypatch.setattr(lifecycle, "_wait_for_ice_gathering_complete", fake_wait)


def test_create_whip_session_returns_session_and_answer(fake_aiortc, manager, settings) -> None:
    session_id, sdp_answer = asyncio.run(
        lifecycle.create_whip_session(
            "m=video 9 UDP/TLS/RTP/SAVPF 96\na=sendrecv\na=rtpmap:96 H264/90000",
            manager,
            settings,
        )
    )

    assert session_id
    assert sdp_answer == "answer-sdp"
    assert manager.get_session(session_id).source_url == f"webrtc://{session_id}"


def test_create_whip_session_rejects_non_h264(fake_aiortc, manager, settings) -> None:
    with pytest.raises(WHIPNegotiationError):
        asyncio.run(
            lifecycle.create_whip_session(
                "m=video 9 UDP/TLS/RTP/SAVPF 96\na=sendrecv\na=rtpmap:96 VP8/90000",
                manager,
                settings,
            )
        )


def test_create_whip_session_rejects_recvonly(fake_aiortc, manager, settings) -> None:
    with pytest.raises(WHIPNegotiationError):
        asyncio.run(
            lifecycle.create_whip_session(
                "m=video 9 UDP/TLS/RTP/SAVPF 96\na=recvonly\na=rtpmap:96 H264/90000",
                manager,
                settings,
            )
        )


def test_create_whip_session_rejects_when_max_sessions_reached(fake_aiortc, manager, settings) -> None:
    asyncio.run(
        lifecycle.create_whip_session(
            "m=video 9 UDP/TLS/RTP/SAVPF 96\na=sendrecv\na=rtpmap:96 H264/90000",
            manager,
            settings,
        )
    )
    with pytest.raises(MaxSessionsReached):
        asyncio.run(
            lifecycle.create_whip_session(
                "m=video 9 UDP/TLS/RTP/SAVPF 96\na=sendrecv\na=rtpmap:96 H264/90000",
                manager,
                settings,
            )
        )


def test_delete_whip_session_returns_true_for_existing(fake_aiortc, manager, settings) -> None:
    session_id, _ = asyncio.run(
        lifecycle.create_whip_session(
            "m=video 9 UDP/TLS/RTP/SAVPF 96\na=sendrecv\na=rtpmap:96 H264/90000",
            manager,
            settings,
        )
    )

    assert asyncio.run(lifecycle.delete_whip_session(session_id, manager)) is True


def test_delete_whip_session_returns_false_for_unknown(manager) -> None:
    assert asyncio.run(lifecycle.delete_whip_session("missing", manager)) is False


def test_concurrent_deletes_are_deduplicated(fake_aiortc, manager, settings) -> None:
    session_id, _ = asyncio.run(
        lifecycle.create_whip_session(
            "m=video 9 UDP/TLS/RTP/SAVPF 96\na=sendrecv\na=rtpmap:96 H264/90000",
            manager,
            settings,
        )
    )

    async def run_deletes():
        return await asyncio.gather(
            lifecycle.delete_whip_session(session_id, manager),
            lifecycle.delete_whip_session(session_id, manager),
        )

    first, second = asyncio.run(run_deletes())
    assert {first, second} == {True}


def test_orphan_reaper_logs_metric_and_survives_delete_failure(monkeypatch, manager) -> None:
    session = manager.create_session("webrtc://orphan", ProviderType.WEBRTC, session_id="orphan")
    session.transition_to(lifecycle.SessionState.CONNECTING)
    _whip_sessions["orphan"] = WhipPeerSession(
        session_id="orphan",
        pc=SimpleNamespace(connectionState="new"),
        created_at=datetime.now(timezone.utc) - timedelta(seconds=30),
        media_buffer=session.media_buffer,
    )

    monkeypatch.setattr(lifecycle, "_ORPHAN_REAPER_INTERVAL_SECONDS", 0.01)

    async def fake_delete(session_id, stream_manager):
        del stream_manager
        assert session_id == "orphan"
        _whip_sessions.pop(session_id, None)
        raise RuntimeError("boom")

    monkeypatch.setattr(lifecycle, "delete_whip_session", fake_delete)
    settings = StreamSettings(stream_orphan_grace_seconds=0)

    async def run():
        await lifecycle.start_orphan_reaper(manager, settings)
        await asyncio.sleep(0.05)
        assert lifecycle._orphan_reaper_task is not None
        assert lifecycle._orphan_reaper_task.done() is False

    asyncio.run(run())

    assert REGISTRY.get_sample_value(
        "cortex_stream_errors_total",
        {"provider_type": "webrtc", "error_type": "orphan_reaped"},
    ) == 1.0
