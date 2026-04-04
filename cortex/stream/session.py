from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, TYPE_CHECKING

from cortex.stream.exceptions import InvalidStateTransition
from cortex.stream.metrics import record_session_failed
from cortex.stream.types import ProviderType, SessionState, VALID_TRANSITIONS

if TYPE_CHECKING:
    from cortex.stream.media.source import MediaBuffer
    from cortex.stream.providers.base import StreamProvider


@dataclass(slots=True)
class StreamSession:
    session_id: str
    provider_type: ProviderType
    source_url: str
    state: SessionState = SessionState.CREATED
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    activated_at: datetime | None = None
    closed_at: datetime | None = None
    media_buffer: MediaBuffer | None = None
    provider_handle: StreamProvider | None = None
    analysis_job_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    retry_count: int = 0
    on_persist: Callable[["StreamSession"], None] | None = field(
        default=None, repr=False
    )

    def transition_to(self, new_state: SessionState) -> None:
        allowed = VALID_TRANSITIONS.get(self.state, set())
        if new_state not in allowed:
            raise InvalidStateTransition(
                f"Invalid stream session transition: {self.state.value} -> {new_state.value}"
            )

        self.state = new_state
        now = datetime.now(timezone.utc)
        if new_state == SessionState.ACTIVE and self.activated_at is None:
            self.activated_at = now
        if new_state == SessionState.FAILED:
            self.retry_count += 1
            record_session_failed(self.provider_type)
        if new_state == SessionState.CLOSED:
            self.closed_at = now
        if self.on_persist is not None:
            self.on_persist(self)

    def can_retry(self) -> bool:
        return self.state == SessionState.FAILED and self.retry_count < 3

    def is_terminal(self) -> bool:
        return self.state == SessionState.CLOSED
