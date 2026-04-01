from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections.abc import Callable
from typing import Any

from cortex.stream.media.demux_worker import (
    FfmpegDemuxWorker,
    build_http_demux_cmd,
)
from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.proxy import resolve_proxy_config
from cortex.stream.types import ProxyConfig

logger = logging.getLogger(__name__)

_TS_PACKET_SIZE = 188
_TS_SYNC_BYTE = 0x47


def mpegts_contains_random_access(payload: bytes) -> bool:
    size = len(payload)
    if size < _TS_PACKET_SIZE:
        return False

    offset = 0
    while offset < size and payload[offset] != _TS_SYNC_BYTE:
        offset += 1

    while offset + _TS_PACKET_SIZE <= size:
        if payload[offset] != _TS_SYNC_BYTE:
            offset += 1
            while offset < size and payload[offset] != _TS_SYNC_BYTE:
                offset += 1
            continue

        adaptation_field_control = (payload[offset + 3] >> 4) & 0x03
        if adaptation_field_control in (2, 3):
            adaptation_length = payload[offset + 4]
            if adaptation_length > 0:
                flags = payload[offset + 5]
                if flags & 0x40:
                    return True

        offset += _TS_PACKET_SIZE

    return False


class FfmpegHttpIngest:
    """HTTP ingest strategy with URL refresh handling."""

    def __init__(
        self,
        url: str,
        media_buffer: MediaBuffer,
        proxy_config: ProxyConfig | None = None,
        headers: str | None = None,
    ) -> None:
        self._url = url
        self._media_buffer = media_buffer
        self._proxy_config = proxy_config
        self._headers = headers
        self._worker: FfmpegDemuxWorker | None = None
        self._stop_event = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._restart_lock = threading.Lock()
        self._url_refresh_callbacks: list[Callable[[str], None]] = []
        self._connected = False

    async def start(self) -> None:
        await asyncio.to_thread(self._start_sync)

    def _start_sync(self) -> None:
        if self._reader_thread is not None and self._reader_thread.is_alive():
            return
        self._stop_event.clear()
        self._restart_with_url(self._url, metadata=self._metadata_with_proxy())

    def subscribe_url_refresh(self, callback: Callable[[str], None]) -> None:
        self._url_refresh_callbacks.append(callback)

    def refresh_url(self, url: str, metadata: dict[str, Any] | None = None) -> None:
        self._restart_with_url(url, metadata or self._metadata_with_proxy())
        for callback in list(self._url_refresh_callbacks):
            callback(url)

    def _metadata_with_proxy(self) -> dict[str, Any]:
        if self._proxy_config is None:
            return {}
        return {"_proxy_url": self._proxy_config.proxy_url}

    def _ensure_reader_thread(self) -> None:
        if self._reader_thread is not None and self._reader_thread.is_alive():
            return
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name=f"FfmpegHttpIngest-{id(self)}",
            daemon=True,
        )
        self._reader_thread.start()

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            worker = self._worker
            chunk = worker.read_chunk() if worker is not None else b""
            if chunk:
                try:
                    self._media_buffer.append(
                        chunk,
                        time.monotonic(),
                        mpegts_contains_random_access(chunk),
                    )
                except Exception:
                    logger.exception("[FfmpegHttpIngest] MediaBuffer append failed")
                continue

            if self._stop_event.is_set():
                break
            if worker is not self._worker:
                continue
            if worker is not None and worker.process is not None and worker.process.poll() is not None:
                self._connected = False
                logger.warning("[FfmpegHttpIngest] ffmpeg exited for %s", self._url)
                break
            time.sleep(0.05)

    def _restart_with_url(
        self,
        direct_url: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self._restart_lock:
            if self._stop_event.is_set():
                return
            if self._worker is not None:
                self._worker.stop()
            proxy_url = _extract_proxy_url(metadata)
            headers = self._headers
            self._worker = FfmpegDemuxWorker(
                direct_url,
                cmd_builder=lambda stream: build_http_demux_cmd(
                    stream,
                    proxy_url=proxy_url,
                    headers=headers,
                ),
                subprocess_env=_build_subprocess_proxy_env(proxy_url),
            )
            self._worker.start()
            self._connected = True
            self._ensure_reader_thread()
            self._url = direct_url

    async def stop(self) -> None:
        await asyncio.to_thread(self._stop_sync)

    def _stop_sync(self) -> None:
        with self._restart_lock:
            self._stop_event.set()
            self._connected = False
            worker = self._worker
            self._worker = None
        if worker is not None:
            worker.stop()
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.0)
        self._reader_thread = None

    def is_connected(self) -> bool:
        return (
            self._connected
            and self._reader_thread is not None
            and self._reader_thread.is_alive()
        )


def _extract_proxy_url(metadata: dict[str, Any] | None) -> str | None:
    if not isinstance(metadata, dict):
        return None
    proxy_value = metadata.get("_proxy_url")
    if isinstance(proxy_value, str) and proxy_value:
        return proxy_value
    return None


def _build_subprocess_proxy_env(proxy_url: str | None) -> dict[str, str] | None:
    if not proxy_url:
        return None
    env = os.environ.copy()
    env.update(
        {
            "HTTP_PROXY": proxy_url,
            "HTTPS_PROXY": proxy_url,
            "http_proxy": proxy_url,
            "https_proxy": proxy_url,
        }
    )
    return env
