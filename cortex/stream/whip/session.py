from __future__ import annotations

"""Legacy note:

WHIP/WebRTC was the earlier public ingest path. Trio now uses camera-scoped
HTTP MPEG-TS ingest for the active public upload interface because it works
with simple outbound HTTP transport and NAT-friendly edge deployment.

This module is retained only as legacy reference code and is not part of the active public ingest path.
"""

import asyncio
from dataclasses import dataclass
from datetime import datetime
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cortex.stream.media.source import MediaBuffer
    from cortex.stream.manager import StreamManager

_WEBRTC_SCHEME = "webrtc://"
_KEYFRAME_REQUEST_MIN_INTERVAL_SECONDS = 1.0

_whip_sessions: dict[str, "WhipPeerSession"] = {}


@dataclass
class WhipPeerSession:
    session_id: str
    pc: object
    created_at: datetime
    closed: bool = False
    loop: asyncio.AbstractEventLoop | None = None
    video_task: asyncio.Task[None] | None = None
    receiver: object | None = None
    last_frame_at: float | None = None
    media_buffer: MediaBuffer | None = None
    stream_manager: StreamManager | None = None
    _last_keyframe_request_at: float | None = None

    def mark_closed(self) -> None:
        self.closed = True

    def request_keyframe(self) -> bool:
        if self.closed or self.loop is None or self.receiver is None:
            return False

        now = time.monotonic()
        if self._last_keyframe_request_at is not None:
            if (
                now - self._last_keyframe_request_at
                < _KEYFRAME_REQUEST_MIN_INTERVAL_SECONDS
            ):
                return False
        self._last_keyframe_request_at = now

        from cortex.stream.whip.ingest import _request_pli

        future = asyncio.run_coroutine_threadsafe(
            _request_pli(self.receiver, self.session_id),
            self.loop,
        )
        future.add_done_callback(self._log_keyframe_request_result)
        return True

    @staticmethod
    def _log_keyframe_request_result(future) -> None:
        try:
            future.result()
        except Exception:
            pass


def get_whip_session(session_id: str) -> WhipPeerSession | None:
    return _whip_sessions.get(session_id)


__all__ = [
    "WhipPeerSession",
    "_WEBRTC_SCHEME",
    "_whip_sessions",
    "get_whip_session",
]
