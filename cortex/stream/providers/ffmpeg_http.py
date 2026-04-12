from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections.abc import Callable
from typing import Any

from cortex.stream.config import StreamSettings
from cortex.stream.media.demux_worker import (
    FfmpegDemuxWorker,
    build_http_demux_cmd,
)
from cortex.stream.media.keyframe import mpegts_contains_decodable_keyframe
from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.base import StreamProvider
from cortex.stream.types import ProxyConfig

logger = logging.getLogger(__name__)

DEFAULT_HTTP_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/135.0.0.0 Safari/537.36"
)


class FfmpegHttpIngest(StreamProvider):
    """HTTP ingest strategy with URL refresh handling."""

    def __init__(
        self,
        url: str,
        media_buffer: MediaBuffer,
        settings: StreamSettings | None = None,
        proxy_config: ProxyConfig | None = None,
        headers: str | None = None,
    ) -> None:
        self._url = url
        self._media_buffer = media_buffer
        self._settings = settings or StreamSettings()
        self._proxy_config = proxy_config
        self._headers = headers
        self._url_resolver: (
            Callable[[str], tuple[str, dict[str, Any] | None]] | None
        ) = None
        self._worker: FfmpegDemuxWorker | None = None
        self._stop_event = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._restart_lock = threading.Lock()
        self._url_refresh_callbacks: list[Callable[[str], None]] = []
        self._connected = False
        self._last_chunk_at = time.monotonic()

    async def start(self) -> None:
        await asyncio.to_thread(self._start_sync)

    def _start_sync(self) -> None:
        if self._reader_thread is not None and self._reader_thread.is_alive():
            return
        self._stop_event.clear()
        self._restart_with_url(self._url, metadata=self._metadata_with_proxy())

    def subscribe_url_refresh(self, callback: Callable[[str], None]) -> None:
        self._url_refresh_callbacks.append(callback)

    def set_url_resolver(
        self,
        resolver: Callable[[str], tuple[str, dict[str, Any] | None]],
    ) -> None:
        """Register a callback invoked before every restart.

        The resolver receives the current URL and must return
        ``(new_url, metadata)``.  If it raises, the restart falls back
        to the current URL.
        """
        self._url_resolver = resolver

    def update_headers(self, headers: str | None) -> None:
        """Replace the HTTP headers used on the next restart."""
        self._headers = headers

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

    def _resolve_and_restart(self) -> None:
        url = self._url
        metadata = self._metadata_with_proxy()
        if self._url_resolver is not None:
            try:
                url, metadata = self._url_resolver(url)
            except Exception:
                logger.warning(
                    "[FfmpegHttpIngest] URL resolver failed, restarting with current URL",
                    exc_info=True,
                )
        self._restart_with_url(url, metadata)

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            worker = self._worker
            chunk = (
                worker.read_chunk(timeout_seconds=0.25) if worker is not None else b""
            )
            if chunk:
                self._last_chunk_at = time.monotonic()
                try:
                    self._media_buffer.append(
                        chunk,
                        time.monotonic(),
                        mpegts_contains_decodable_keyframe(chunk),
                    )
                except Exception:
                    logger.exception("[FfmpegHttpIngest] MediaBuffer append failed")
                continue

            if self._stop_event.is_set():
                break
            if worker is not self._worker:
                continue
            if (
                worker is not None
                and worker.process is not None
                and worker.process.poll() is not None
            ):
                self._connected = False
                logger.warning(
                    "[FfmpegHttpIngest] ffmpeg exited for %s — restarting", self._url
                )
                self._resolve_and_restart()
                if not self._stop_event.is_set():
                    time.sleep(0.5)
                continue
            idle_for = time.monotonic() - self._last_chunk_at
            if idle_for >= self._settings.stream_ingest_idle_timeout_seconds:
                self._connected = False
                logger.warning(
                    "[FfmpegHttpIngest] no data for %.1fs from %s — restarting",
                    idle_for,
                    self._url,
                )
                self._resolve_and_restart()
                if not self._stop_event.is_set():
                    time.sleep(0.5)
                continue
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
            headers = _merge_http_headers(
                _default_http_headers_for_url(direct_url),
                self._headers,
            )
            self._worker = FfmpegDemuxWorker(
                direct_url,
                cmd_builder=lambda stream: build_http_demux_cmd(
                    stream,
                    proxy_url=proxy_url,
                    headers=headers,
                    analysis_width=self._settings.stream_analysis_width,
                    analysis_height=self._settings.stream_analysis_height,
                    analysis_fps=self._settings.stream_analysis_fps,
                ),
                subprocess_env=_build_subprocess_proxy_env(proxy_url),
            )
            self._worker.start()
            self._connected = True
            self._last_chunk_at = time.monotonic()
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


def _default_http_headers_for_url(url: str) -> str:
    headers = {"User-Agent": DEFAULT_HTTP_USER_AGENT}
    return "".join(f"{name}: {value}\r\n" for name, value in headers.items())


def _parse_http_headers(headers: str | None) -> dict[str, tuple[str, str]]:
    parsed: dict[str, tuple[str, str]] = {}
    if not headers:
        return parsed
    for raw_line in headers.splitlines():
        line = raw_line.strip()
        if not line or ":" not in line:
            continue
        name, value = line.split(":", 1)
        normalized = name.strip().lower()
        parsed[normalized] = (name.strip(), value.strip())
    return parsed


def _merge_http_headers(defaults: str | None, explicit: str | None) -> str | None:
    merged = _parse_http_headers(defaults)
    merged.update(_parse_http_headers(explicit))
    if not merged:
        return None
    return "".join(f"{name}: {value}\r\n" for name, value in merged.values())
