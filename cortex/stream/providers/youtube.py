from __future__ import annotations

import asyncio
import atexit
import logging
import os
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from cortex.stream.config import StreamSettings
from cortex.stream.exceptions import StreamResolutionError
from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.base import StreamProvider
from cortex.stream.providers.cookies import CookieRotator
from cortex.stream.providers.ffmpeg_http import FfmpegHttpIngest
from cortex.stream.providers.proxy import resolve_proxy_config
from cortex.stream.types import ProxyConfig, StreamCacheEntry

logger = logging.getLogger(__name__)

try:
    import yt_dlp
except ModuleNotFoundError:
    yt_dlp = None

try:
    from cachetools import TTLCache
except ModuleNotFoundError:
    TTLCache = None


_RATE_LIMIT_PATTERNS = (
    "429",
    "rate",
    "too many",
    "confirm you",
    "not a bot",
)


def _require_runtime_dependencies() -> None:
    if yt_dlp is None or TTLCache is None:
        raise RuntimeError(
            "yt-dlp and cachetools are required for YouTube support; install dependencies from requirements.txt"
        )


def _is_rate_limited_error(error_msg: str) -> bool:
    return any(pattern in error_msg for pattern in _RATE_LIMIT_PATTERNS)


def _extract_codec(info: dict) -> str | None:
    codec = info.get("vcodec")
    if not codec:
        requested_formats = info.get("requested_formats", [])
        for fmt in requested_formats:
            if isinstance(fmt, dict) and fmt.get("vcodec"):
                codec = fmt["vcodec"]
                break
    if codec and (codec.startswith("avc1") or codec.startswith("h264")):
        return "h264"
    if codec and (codec.startswith("vp9") or codec.startswith("vp09")):
        return "vp9"
    return codec


class StreamURLCache:
    """TTL cache for resolved YouTube stream URLs with background refresh."""

    def __init__(
        self,
        settings: StreamSettings,
        cookie_rotator: CookieRotator | None = None,
        proxy_config: ProxyConfig | None = None,
        maxsize: int = 100,
        refresh_margin: float = 0.8,
    ) -> None:
        _require_runtime_dependencies()
        self._settings = settings
        self._cookie_rotator = cookie_rotator
        self._proxy_config = proxy_config
        self._default_ttl = settings.stream_url_ttl_seconds
        self._cache: TTLCache[str, StreamCacheEntry] = TTLCache(
            maxsize=maxsize,
            ttl=self._default_ttl,
        )
        self._refresh_margin = refresh_margin
        self._lock = threading.Lock()
        self._subscribers: dict[str, set[Callable[[str, dict], None]]] = {}
        self._stop_event = threading.Event()
        self._refresh_thread = threading.Thread(
            target=self._refresh_loop,
            daemon=True,
            name="StreamURLCache-Refresh",
        )
        self._refresh_thread.start()

    def subscribe(
        self, stream_input_url: str, callback: Callable[[str, dict], None]
    ) -> None:
        with self._lock:
            self._subscribers.setdefault(stream_input_url, set()).add(callback)

    def unsubscribe(
        self, stream_input_url: str, callback: Callable[[str, dict], None]
    ) -> None:
        with self._lock:
            callbacks = self._subscribers.get(stream_input_url)
            if callbacks is None:
                return
            callbacks.discard(callback)
            if not callbacks:
                del self._subscribers[stream_input_url]

    def _notify_subscribers(
        self, stream_input_url: str, direct_url: str, metadata: dict
    ) -> None:
        with self._lock:
            callbacks = set(self._subscribers.get(stream_input_url, set()))
        for callback in callbacks:
            callback(direct_url, metadata)

    def stop(self) -> None:
        self._stop_event.set()
        if self._refresh_thread.is_alive():
            self._refresh_thread.join(timeout=2.0)

    def parse_url_expiration(self, direct_url: str) -> float | None:
        query = parse_qs(urlparse(direct_url).query)
        for key in ("expire", "expires", "exp"):
            values = query.get(key)
            if not values:
                continue
            try:
                return float(values[0])
            except (TypeError, ValueError):
                continue
        return None

    def get_stream_info(
        self, stream_input_url: str, force_refresh: bool = False
    ) -> tuple[str, dict]:
        if not force_refresh:
            with self._lock:
                entry = self._cache.get(stream_input_url)
                if entry is not None:
                    return entry.url, entry.metadata

        direct_url, codec, metadata = self._fetch(stream_input_url)
        expire_ts = self.parse_url_expiration(direct_url)
        if not expire_ts:
            expire_ts = time.time() + self._default_ttl

        entry = StreamCacheEntry(
            url=direct_url,
            metadata=metadata or {},
            codec=codec,
            expire_ts=expire_ts,
        )
        with self._lock:
            self._cache[stream_input_url] = entry

        if force_refresh:
            self._notify_subscribers(stream_input_url, direct_url, metadata or {})
        return direct_url, metadata or {}

    def _fetch(
        self, stream_input_url: str, force_direct: bool = False
    ) -> tuple[str, str | None, dict]:
        proxy_config = None if force_direct else self._proxy_config
        max_retries = 1
        if not proxy_config and self._cookie_rotator and self._cookie_rotator.cookies:
            max_retries = len(self._cookie_rotator.cookies)

        last_error: Exception | None = None
        for _ in range(max_retries):
            cookie_file = None
            if (
                not proxy_config
                and self._cookie_rotator
                and self._cookie_rotator.cookies
            ):
                cookie_file = self._cookie_rotator.get_next_cookie()
                if not cookie_file:
                    raise StreamResolutionError(
                        "All YouTube cookies are rate-limited. Please wait for cooldown."
                    )

            ydl_opts = {
                "quiet": True,
                "no_warnings": True,
                "skip_download": True,
                "extract_flat": False,
                "noplaylist": True,
            }
            if cookie_file:
                ydl_opts["cookiefile"] = cookie_file
            if proxy_config:
                ydl_opts["proxy"] = proxy_config.proxy_url
                if proxy_config.headers:
                    ydl_opts["http_headers"] = proxy_config.headers

            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(stream_input_url, download=False)
            except Exception as exc:
                last_error = exc
                error_msg = str(exc).lower()
                if (
                    cookie_file
                    and self._cookie_rotator is not None
                    and _is_rate_limited_error(error_msg)
                ):
                    self._cookie_rotator.mark_blocked(cookie_file)
                    continue
                if proxy_config and proxy_config.fallback_to_direct:
                    return self._fetch(stream_input_url, force_direct=True)
                raise StreamResolutionError(f"yt-dlp error: {str(exc)[:200]}") from exc

            if not info:
                raise StreamResolutionError("yt-dlp returned no info")

            direct_url = info.get("url")
            if not direct_url:
                formats = info.get("formats", [])
                if formats:
                    direct_url = formats[-1].get("url")
            if not direct_url:
                raise StreamResolutionError("yt-dlp returned empty URL")

            codec = _extract_codec(info)

            metadata = {
                "platform": "youtube",
                "stream_id": info.get("id"),
                "title": (info.get("title") or "Unknown")[:50],
                "channel": info.get("channel") or info.get("uploader"),
                "thumbnail_url": info.get("thumbnail"),
                "viewer_count": info.get("concurrent_view_count"),
                "is_live": info.get("is_live"),
                "live_status": info.get("live_status"),
            }
            if proxy_config is not None:
                metadata["_proxy_url"] = proxy_config.proxy_url
            return direct_url, codec, metadata

        raise StreamResolutionError(f"yt-dlp fetch failed: {last_error}")

    def _refresh_loop(self) -> None:
        while not self._stop_event.wait(timeout=30):
            now = time.time()
            to_refresh: list[str] = []
            with self._lock:
                for stream_input_url, entry in list(self._cache.items()):
                    if entry.expire_ts is None:
                        continue
                    time_until_expire = entry.expire_ts - now
                    refresh_threshold = self._default_ttl * (1 - self._refresh_margin)
                    if time_until_expire <= refresh_threshold:
                        to_refresh.append(stream_input_url)

            for url in to_refresh:
                try:
                    self.get_stream_info(url, force_refresh=True)
                except Exception as exc:
                    logger.warning(
                        "[StreamURLCache] Auto-refresh failed for %s: %s", url, exc
                    )


class YouTubeProvider(StreamProvider):
    def __init__(
        self, youtube_url: str, media_buffer: MediaBuffer, settings: StreamSettings
    ):
        self._youtube_url = youtube_url
        self._media_buffer = media_buffer
        self._settings = settings
        self._cookies_temp_dir: str | None = None
        self._cookie_rotator = self._build_cookie_rotator()
        self._proxy_config = resolve_proxy_config(settings)
        self._cache = StreamURLCache(
            settings=settings,
            cookie_rotator=self._cookie_rotator,
            proxy_config=self._proxy_config,
        )
        self._ingest: FfmpegHttpIngest | None = None
        self._connected = False
        self._last_direct_url: str | None = None

    def _build_cookie_rotator(self) -> CookieRotator | None:
        cookie_contents = [
            self._settings.youtube_cookies_1,
            self._settings.youtube_cookies_2,
            self._settings.youtube_cookies_3,
            self._settings.youtube_cookies_4,
            self._settings.youtube_cookies_5,
        ]
        cookies_to_write = [content for content in cookie_contents if content]
        if not cookies_to_write:
            return None

        self._cookies_temp_dir = tempfile.mkdtemp(prefix="cortex_youtube_cookies_")
        for idx, content in enumerate(cookies_to_write, start=1):
            cookie_path = Path(self._cookies_temp_dir) / f"cookie_{idx}.txt"
            cookie_path.write_text(content)

        def cleanup_temp_cookies() -> None:
            if self._cookies_temp_dir and os.path.exists(self._cookies_temp_dir):
                import shutil

                shutil.rmtree(self._cookies_temp_dir, ignore_errors=True)

        atexit.register(cleanup_temp_cookies)
        return CookieRotator(
            self._cookies_temp_dir,
            self._settings.youtube_cookie_cooldown_seconds,
        )

    async def start(self) -> None:
        direct_url, _metadata = await asyncio.to_thread(
            self._cache.get_stream_info, self._youtube_url
        )
        self._last_direct_url = direct_url
        self._ingest = FfmpegHttpIngest(
            direct_url,
            self._media_buffer,
            proxy_config=self._proxy_config,
        )
        self._cache.subscribe(self._youtube_url, self._on_url_refreshed)
        await self._ingest.start()
        self._connected = self._ingest.is_connected()

    def _on_url_refreshed(self, direct_url: str, metadata: dict) -> None:
        self._last_direct_url = direct_url
        if self._ingest is None:
            return
        self._ingest.refresh_url(direct_url, metadata)
        self._connected = self._ingest.is_connected()

    async def stop(self) -> None:
        self._cache.unsubscribe(self._youtube_url, self._on_url_refreshed)
        if self._ingest is not None:
            await self._ingest.stop()
            self._ingest = None
        self._cache.stop()
        self._connected = False

    def is_connected(self) -> bool:
        return (
            self._connected and self._ingest is not None and self._ingest.is_connected()
        )
