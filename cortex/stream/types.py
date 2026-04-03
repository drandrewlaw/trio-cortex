from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from cortex.stream.providers.base import StreamProvider


class ProviderType(str, Enum):
    WEBRTC = "webrtc"
    YOUTUBE = "youtube"
    RTSP = "rtsp"
    HTTP_MPEGTS = "http_mpegts"


class SessionState(str, Enum):
    CREATED = "created"
    CONNECTING = "connecting"
    ACTIVE = "active"
    DRAINING = "draining"
    FAILED = "failed"
    CLOSED = "closed"


VALID_TRANSITIONS: dict[SessionState, set[SessionState]] = {
    SessionState.CREATED: {SessionState.CONNECTING, SessionState.CLOSED},
    SessionState.CONNECTING: {SessionState.ACTIVE, SessionState.FAILED, SessionState.CLOSED},
    SessionState.ACTIVE: {SessionState.DRAINING},
    SessionState.DRAINING: {SessionState.CLOSED},
    SessionState.FAILED: {SessionState.CONNECTING, SessionState.CLOSED},
    SessionState.CLOSED: set(),
}


class FrameSource(Protocol):
    """Protocol for anything that delivers video frames to the analysis pipeline."""

    async def get_frame(self) -> tuple[np.ndarray, float] | None: ...

    async def get_clip(self, duration_seconds: float) -> bytes | None: ...

    def is_active(self) -> bool: ...

    async def release(self) -> None: ...


@dataclass(slots=True)
class ProxyConfig:
    provider: str
    proxy_url: str
    headers: dict[str, str]
    fallback_to_direct: bool = True


@dataclass(slots=True)
class StreamCacheEntry:
    url: str
    metadata: dict[str, object]
    codec: str | None
    expire_ts: float | None


ProviderHandle = "StreamProvider"


@dataclass(slots=True)
class StreamEvent:
    """Emitted by session lifecycle hooks."""

    event_type: str
    session_id: str
    provider_type: ProviderType
    timestamp: float
    error: str | None = None
