from __future__ import annotations

import asyncio
import contextlib
import logging
import time

from cortex.stream.config import StreamSettings
from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.base import StreamProvider
from cortex.stream.media.demux_worker import build_rtsp_demux_cmd
from cortex.stream.providers.ffmpeg_http import mpegts_contains_decodable_keyframe

logger = logging.getLogger(__name__)

_READ_CHUNK_SIZE = 64 * 1024


class RTSPProvider(StreamProvider):
    def __init__(
        self, rtsp_url: str, media_buffer: MediaBuffer, settings: StreamSettings
    ):
        self._rtsp_url = rtsp_url
        self._media_buffer = media_buffer
        self._settings = settings
        self._process: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._connected = False

    async def start(self) -> None:
        if self._process is not None and self._process.returncode is None:
            return

        self._process = await asyncio.create_subprocess_exec(
            *build_rtsp_demux_cmd(
                self._rtsp_url,
                analysis_width=self._settings.stream_analysis_width,
                analysis_height=self._settings.stream_analysis_height,
                analysis_fps=self._settings.stream_analysis_fps,
            ),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._connected = True
        self._reader_task = asyncio.create_task(self._read_stdout())

    async def _read_stdout(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            self._connected = False
            return

        try:
            while True:
                chunk = await process.stdout.read(_READ_CHUNK_SIZE)
                if not chunk:
                    break
                self._media_buffer.append(
                    chunk,
                    captured_at=time.monotonic(),
                    is_keyframe=mpegts_contains_decodable_keyframe(chunk),
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("[RTSPProvider] Failed reading ffmpeg stdout")
        finally:
            self._connected = False

    async def stop(self) -> None:
        if self._reader_task is not None:
            self._reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reader_task
            self._reader_task = None

        process = self._process
        self._process = None
        if process is None:
            self._connected = False
            return

        if process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()

        self._connected = False

    def is_connected(self) -> bool:
        return (
            self._connected
            and self._process is not None
            and self._process.returncode is None
        )
