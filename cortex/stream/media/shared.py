from __future__ import annotations

import asyncio
import logging
import time

from cortex.stream.media.source import MediaBuffer
from cortex.stream.metrics import record_consumer_lag

logger = logging.getLogger("cortex.stream.media.shared")


class SharedBuffer:
    """Per-consumer handle to a shared MediaBuffer.

    Owns the consumer's attach/detach lifecycle, dedup state, and lag
    tracking.  Use as a context manager so detach is guaranteed even on
    exceptions::

        with SharedBuffer(buffer, owner_id="session-123") as handle:
            frame = await handle.get_frame(timeout_seconds=5.0)

    The underlying ``MediaBuffer`` is accessible via ``.buffer`` for
    direct operations (append, snapshot, etc.).
    """

    def __init__(
        self,
        buffer: MediaBuffer,
        owner_id: str,
        lag_threshold: int = 30,
    ) -> None:
        self._buffer = buffer
        self._owner_id = owner_id
        self._attached = False
        self._last_returned_counter: int = 0
        self._lag_threshold = lag_threshold

    @property
    def buffer(self) -> MediaBuffer:
        return self._buffer

    @property
    def owner_id(self) -> str:
        return self._owner_id

    def __enter__(self) -> SharedBuffer:
        if not self._attached:
            self._buffer.attach(self._owner_id)
            self._attached = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if self._attached:
            self._buffer.detach(self._owner_id)
            self._attached = False
        return False

    async def get_frame(
        self, timeout_seconds: float = 10.0
    ) -> tuple[object, float] | None:
        deadline = time.monotonic() + timeout_seconds

        while True:
            current = self._buffer.append_count

            if (
                self._last_returned_counter > 0
                and current == self._last_returned_counter
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                await asyncio.sleep(min(0.1, remaining))
                continue

            if self._last_returned_counter > 0:
                lag = max(0, current - self._last_returned_counter - 1)
                if lag > 0:
                    if self._buffer._session_id is not None:
                        record_consumer_lag(self._buffer._session_id, lag)
                    if lag > self._lag_threshold:
                        logger.warning(
                            "Consumer %s exceeded lag threshold (%d > %d frames), fast-forwarding",
                            self._owner_id,
                            lag,
                            self._lag_threshold,
                        )
                        self._last_returned_counter = current - 1
                        continue

            result = await self._buffer.get_frame(
                timeout_seconds=max(0.5, deadline - time.monotonic()),
            )
            if result is not None:
                self._last_returned_counter = current
                return result

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            await asyncio.sleep(min(0.1, remaining))

    async def capture_clip(self, duration_seconds: float) -> bytes | None:
        return await self._buffer.capture_clip(duration_seconds=duration_seconds)

    async def get_clip(self, duration_seconds: float) -> bytes | None:
        return await self._buffer.get_clip(duration_seconds=duration_seconds)

    def snapshot(self) -> tuple[int, float | None, float | None]:
        return self._buffer.snapshot()

    @property
    def consumer_count(self) -> int:
        return self._buffer.consumer_count

    def is_active(self) -> bool:
        return self._buffer.is_active()
