"""Generic yt_dlp-based HLS resolver and StreamProvider wrapper."""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qs, urlparse

from cortex.stream.config import StreamSettings
from cortex.stream.exceptions import StreamResolutionError
from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.base import StreamProvider
from cortex.stream.providers.ffmpeg_http import FfmpegHttpIngest
from cortex.stream.types import ProxyConfig

logger = logging.getLogger(__name__)

try:
    import yt_dlp
except ModuleNotFoundError:
    yt_dlp = None  # type: ignore[assignment]


@dataclass(slots=True)
class ResolvedStreamContract:
    """Result of resolving an HLS stream URL via yt_dlp."""

    url: str
    headers: dict[str, str]
    expire_ts: float | None = None


def _headers_dict_to_ffmpeg_str(headers: dict[str, str]) -> str | None:
    """Convert a headers dict to the ffmpeg ``-headers`` string format."""
    if not headers:
        return None
    return "\r\n".join(f"{k}: {v}" for k, v in headers.items()) + "\r\n"


def _parse_expire_ts(url: str) -> float | None:
    """Extract an expiry timestamp from URL query parameters."""
    query = parse_qs(urlparse(url).query)
    for key in ("expire", "expires", "exp"):
        values = query.get(key)
        if not values:
            continue
        try:
            return float(values[0])
        except (TypeError, ValueError):
            continue
    return None


class HLSStreamResolver:
    """Synchronous yt_dlp wrapper that resolves a page URL to an HLS stream."""

    def __init__(self, proxy_config: ProxyConfig | None = None) -> None:
        self._proxy_config = proxy_config

    def resolve(self, url: str) -> ResolvedStreamContract:
        """Resolve *url* to an HLS stream contract via yt_dlp.

        Raises :class:`StreamResolutionError` on any failure.
        """
        if yt_dlp is None:
            raise StreamResolutionError(
                "yt-dlp is not installed; cannot resolve HLS stream"
            )

        ydl_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "extract_flat": False,
            "noplaylist": True,
        }
        if self._proxy_config is not None:
            ydl_opts["proxy"] = self._proxy_config.proxy_url
            if self._proxy_config.headers:
                ydl_opts["http_headers"] = self._proxy_config.headers

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
        except Exception as exc:
            raise StreamResolutionError(f"yt-dlp extraction failed: {exc}") from exc

        if not info:
            raise StreamResolutionError("yt-dlp returned no info")

        # --- choose best format ------------------------------------------------
        stream_url: str | None = None
        headers: dict[str, str] = {}

        # 1) top-level URL (direct HLS or single-format extractors)
        top_url = info.get("url")
        formats = info.get("formats") or []

        # 2) find HLS formats (m3u8 protocol / ext / URL contains .m3u8)
        hls_formats = [
            f
            for f in formats
            if f.get("protocol") == "m3u8"
            or f.get("ext") == "m3u8"
            or ".m3u8" in (f.get("url") or "")
        ]

        if hls_formats:
            # use the last (typically highest quality)
            chosen = hls_formats[-1]
            stream_url = chosen.get("url")
            headers = chosen.get("http_headers") or {}
        elif top_url:
            stream_url = top_url
            headers = info.get("http_headers") or {}
        elif formats:
            # last format as fallback
            chosen = formats[-1]
            stream_url = chosen.get("url")
            headers = chosen.get("http_headers") or {}

        if not stream_url:
            raise StreamResolutionError("yt-dlp returned no usable HLS stream URL")

        expire_ts = _parse_expire_ts(stream_url)

        return ResolvedStreamContract(
            url=stream_url,
            headers=headers,
            expire_ts=expire_ts,
        )


class HLSResolverProvider(StreamProvider):
    """StreamProvider that uses yt_dlp to resolve HLS URLs and ingests via ffmpeg."""

    def __init__(
        self,
        source_url: str,
        media_buffer: MediaBuffer,
        settings: StreamSettings | None = None,
        proxy_config: ProxyConfig | None = None,
    ) -> None:
        self._source_url = source_url
        self._media_buffer = media_buffer
        self._settings = settings or StreamSettings()
        self._proxy_config = proxy_config
        self._resolver = HLSStreamResolver(proxy_config=proxy_config)
        self._ingest: FfmpegHttpIngest | None = None
        self._current_contract: ResolvedStreamContract | None = None
        self._refresh_task: asyncio.Task | None = None
        self._connected = False

    # -- provider interface --------------------------------------------------

    async def start(self) -> None:
        contract = await asyncio.to_thread(self._resolver.resolve, self._source_url)
        self._current_contract = contract
        self._ingest = self._create_ingest(contract)
        await self._ingest.start()
        self._connected = True
        if self._refresh_task is None or self._refresh_task.done():
            self._refresh_task = asyncio.create_task(self._refresh_loop())

    async def stop(self) -> None:
        if self._refresh_task is not None:
            self._refresh_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._refresh_task
            self._refresh_task = None
        if self._ingest is not None:
            await self._ingest.stop()
            self._ingest = None
        self._connected = False

    def is_connected(self) -> bool:
        return (
            self._connected and self._ingest is not None and self._ingest.is_connected()
        )

    # -- periodic refresh ----------------------------------------------------

    async def _refresh_loop(self) -> None:
        interval = getattr(
            self._settings,
            "stream_hls_resolve_refresh_interval_seconds",
            1200,
        )
        while True:
            await asyncio.sleep(interval)
            try:
                contract = await asyncio.to_thread(
                    self._resolver.resolve, self._source_url
                )
            except Exception:
                logger.warning(
                    "HLS refresh failed for %s",
                    self._source_url,
                    exc_info=True,
                )
                continue
            self._current_contract = contract
            if self._ingest is not None:
                metadata: dict[str, Any] = {}
                if self._proxy_config is not None:
                    metadata["_proxy_url"] = self._proxy_config.proxy_url
                self._ingest.refresh_url(contract.url, metadata)

    # -- reactive re-resolution ----------------------------------------------

    def _resolve_for_restart(
        self, current_url: str
    ) -> tuple[str, dict[str, Any] | None]:
        """Callback for :meth:`FfmpegHttpIngest.set_url_resolver`.

        Re-resolves the source URL and returns ``(new_url, metadata)``.
        On failure the exception propagates — FfmpegHttpIngest falls back to
        the current URL.
        """
        contract = self._resolver.resolve(self._source_url)
        self._current_contract = contract

        ffmpeg_headers = _headers_dict_to_ffmpeg_str(contract.headers)
        if self._ingest is not None and ffmpeg_headers is not None:
            self._ingest.update_headers(ffmpeg_headers)

        metadata: dict[str, Any] = {}
        if self._proxy_config is not None:
            metadata["_proxy_url"] = self._proxy_config.proxy_url
        return contract.url, metadata

    # -- ingest factory ------------------------------------------------------

    def _create_ingest(self, contract: ResolvedStreamContract) -> FfmpegHttpIngest:
        ffmpeg_headers = _headers_dict_to_ffmpeg_str(contract.headers)
        ingest = FfmpegHttpIngest(
            contract.url,
            self._media_buffer,
            settings=self._settings,
            proxy_config=self._proxy_config,
            headers=ffmpeg_headers,
        )
        ingest.set_url_resolver(self._resolve_for_restart)
        return ingest
