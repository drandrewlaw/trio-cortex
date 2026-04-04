from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable

from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.base import StreamProvider
from cortex.stream.providers.ffmpeg_http import mpegts_contains_decodable_keyframe

logger = logging.getLogger(__name__)


class HttpMpegtsIngestProvider(StreamProvider):
    def __init__(
        self,
        request,
        media_buffer: MediaBuffer,
        on_first_payload: Callable[[], None] | None = None,
        idle_timeout_seconds: float = 15.0,
    ) -> None:
        self._request = request
        self._media_buffer = media_buffer
        self._on_first_payload = on_first_payload
        self._idle_timeout_seconds = idle_timeout_seconds
        self._task: asyncio.Task[None] | None = None
        self._connected = False
        self._stopped = False
        self._activated = False

    async def start(self) -> None:
        if self._task is not None:
            return
        self._task = asyncio.create_task(
            self._consume(), name="HttpMpegtsIngestProvider"
        )

    async def _consume(self) -> None:
        stream = self._request.stream().__aiter__()
        while True:
            try:
                async with asyncio.timeout(self._idle_timeout_seconds):
                    chunk = await anext(stream)
            except StopAsyncIteration:
                return
            except TimeoutError as exc:
                self._connected = False
                logger.warning(
                    "HTTP MPEG-TS ingest stream hit idle timeout after %.1fs",
                    self._idle_timeout_seconds,
                )
                raise TimeoutError("HTTP MPEG-TS ingest idle timeout") from exc

            if not chunk:
                continue

            if not self._activated:
                self._activated = True
                self._connected = True
                if self._on_first_payload is not None:
                    self._on_first_payload()

            self._media_buffer.append(
                chunk,
                captured_at=time.monotonic(),
                is_keyframe=mpegts_contains_decodable_keyframe(chunk),
            )

    async def wait(self) -> None:
        if self._task is not None:
            await self._task

    async def stop(self) -> None:
        self._stopped = True
        self._connected = False
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    def is_connected(self) -> bool:
        return self._connected and not self._stopped
