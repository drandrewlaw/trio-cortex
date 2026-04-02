from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import sys
from types import ModuleType

import pytest

from cortex.stream.config import StreamSettings
from cortex.stream.manager import StreamManager
from cortex.stream.types import ProviderType, SessionState
from cortex.stream.whip.ingest import _request_pli, annexb_contains_decodable_keyframe
from cortex.stream.whip.session import WhipPeerSession, _whip_sessions


class FakeReceiver:
    def __init__(self):
        self._RTCRtpReceiver__active_ssrc = {1234: datetime.now(timezone.utc)}

    async def _send_rtcp_pli(self, media_ssrc):
        del media_ssrc
        raise RuntimeError("send failed")


def test_request_pli_swallows_send_failures() -> None:
    async def run():
        await _request_pli(FakeReceiver(), "sess-1")

    asyncio.run(run())


def test_annexb_contains_decodable_keyframe_requires_sps_pps_and_idr() -> None:
    payload = (
        b"\x00\x00\x00\x01\x67\x64\x00\x1f"
        b"\x00\x00\x00\x01\x68\xee\x3c\x80"
        b"\x00\x00\x00\x01\x65\x88\x84"
    )

    assert annexb_contains_decodable_keyframe(payload) is True


def test_annexb_contains_decodable_keyframe_rejects_idr_without_headers() -> None:
    payload = b"\x00\x00\x00\x01\x65\x88\x84"

    assert annexb_contains_decodable_keyframe(payload) is False


class FakePeerConnection:
    async def close(self):
        return None


def test_consume_video_track_default_cleanup_uses_session_stream_manager(monkeypatch) -> None:
    mediastreams = ModuleType("aiortc.mediastreams")

    class FakeMediaStreamError(Exception):
        pass

    mediastreams.MediaStreamError = FakeMediaStreamError
    monkeypatch.setitem(sys.modules, "aiortc.mediastreams", mediastreams)

    manager = StreamManager(StreamSettings())
    stream_session = manager.create_session("webrtc://sess-1", ProviderType.WEBRTC, session_id="sess-1")

    whip_session = WhipPeerSession(
        session_id="sess-1",
        pc=FakePeerConnection(),
        created_at=datetime.now(timezone.utc),
        media_buffer=stream_session.media_buffer,
        stream_manager=manager,
    )
    _whip_sessions["sess-1"] = whip_session

    class FakeTrack:
        async def recv(self):
            raise FakeMediaStreamError()

    async def run():
        from cortex.stream.whip.ingest import consume_video_track

        await consume_video_track(whip_session, FakeTrack())

    asyncio.run(run())

    session = manager.get_session("sess-1")
    assert session.state == SessionState.CLOSED
