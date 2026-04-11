"""EarthCam HLS ingest provider with automatic token refresh."""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress

from cortex.stream.config import StreamSettings
from cortex.stream.exceptions import StreamResolutionError
from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.base import StreamProvider
from cortex.stream.providers.ffmpeg_http import FfmpegHttpIngest

logger = logging.getLogger(__name__)

EARTHCAM_HEADERS = "User-Agent: Mozilla/5.0\r\nReferer: https://www.earthcam.com/\r\n"


class EarthCamIngestProvider(StreamProvider):
    """EarthCam HLS wrapper with token refresh support."""

    def __init__(
        self,
        earthcam_key: str,
        media_buffer: MediaBuffer,
        settings: StreamSettings | None = StreamSettings(),
    ):
        self.earthcam_key = earthcam_key
        self.source_url = f"earthcam://{earthcam_key}"
        self._media_buffer = media_buffer
        self._settings = settings
        self.stream_url: str | None = None
        self._provider: FfmpegHttpIngest | None = None
        self._refresh_task: asyncio.Task | None = None

    def _fetch_stream_url(self) -> str:
        from earthcam_proxy import fetch_stream_url

        stream_url = fetch_stream_url(self.earthcam_key)
        if not stream_url:
            raise StreamResolutionError(
                f"Failed to resolve EarthCam stream for {self.earthcam_key}"
            )
        return stream_url

    def _create_provider(self) -> FfmpegHttpIngest:
        stream_url = self._fetch_stream_url()
        self.stream_url = stream_url
        return FfmpegHttpIngest(
            stream_url,
            self._media_buffer,
            settings=self._settings,
            headers=EARTHCAM_HEADERS,
        )

    async def _refresh_loop(self) -> None:
        while True:
            await asyncio.sleep(20 * 60)
            try:
                refreshed_url = await asyncio.to_thread(self._fetch_stream_url)
            except Exception:
                logger.warning(
                    "EarthCam refresh failed for %s",
                    self.earthcam_key,
                    exc_info=True,
                )
                continue
            self.stream_url = refreshed_url
            if self._provider is not None:
                self._provider.refresh_url(refreshed_url)

    async def start(self) -> None:
        if self._provider is None:
            self._provider = await asyncio.to_thread(self._create_provider)
        await self._provider.start()
        if self._refresh_task is None or self._refresh_task.done():
            self._refresh_task = asyncio.create_task(self._refresh_loop())

    async def stop(self) -> None:
        if self._refresh_task is not None:
            self._refresh_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._refresh_task
            self._refresh_task = None
        if self._provider is not None:
            await self._provider.stop()

    def is_connected(self) -> bool:
        return self._provider is not None and self._provider.is_connected()
