from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ProviderType(str, Enum):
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
    SessionState.CONNECTING: {
        SessionState.ACTIVE,
        SessionState.FAILED,
        SessionState.CLOSED,
    },
    SessionState.ACTIVE: {SessionState.DRAINING},
    SessionState.DRAINING: {SessionState.CLOSED},
    SessionState.FAILED: {SessionState.CONNECTING, SessionState.CLOSED},
    SessionState.CLOSED: set(),
}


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


@dataclass(slots=True)
class StreamEvent:
    """Emitted by session lifecycle hooks."""

    event_type: str
    session_id: str
    provider_type: ProviderType
    timestamp: float
    error: str | None = None
