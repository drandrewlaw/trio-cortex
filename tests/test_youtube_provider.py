from __future__ import annotations

import asyncio

import pytest

from cortex.stream.config import StreamSettings
from cortex.stream.exceptions import StreamResolutionError
from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.youtube import (
    YouTubeProvider,
    _extract_codec,
    _is_rate_limited_error,
)


class FakeIngest:
    def __init__(self, url, media_buffer, proxy_config=None):
        self.url = url
        self.media_buffer = media_buffer
        self.proxy_config = proxy_config
        self.started = False
        self.stopped = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True
        self.started = False

    def is_connected(self) -> bool:
        return self.started and not self.stopped

    def refresh_url(self, url: str, metadata: dict | None = None) -> None:
        self.url = url


class FakeCache:
    def __init__(self, *args, **kwargs):
        self.subscribers = {}
        self.stopped = False
        self.calls = 0

    def subscribe(self, url, callback):
        self.subscribers[url] = callback

    def unsubscribe(self, url, callback):
        self.subscribers.pop(url, None)

    def get_stream_info(self, url, force_refresh: bool = False):
        self.calls += 1
        if url == "bad":
            raise StreamResolutionError("resolution failed")
        return f"https://cdn.example/{self.calls}.m3u8?expire=999999", {
            "title": "Live",
            "_proxy_url": "http://proxy",
        }

    def stop(self):
        self.stopped = True

    def emit_refresh(self, url, direct_url):
        self.subscribers[url](direct_url, {"title": "Live"})


@pytest.fixture
def patched_provider(monkeypatch):
    monkeypatch.setattr("cortex.stream.providers.youtube.StreamURLCache", FakeCache)
    monkeypatch.setattr("cortex.stream.providers.youtube.FfmpegHttpIngest", FakeIngest)
    monkeypatch.setattr(
        "cortex.stream.providers.youtube.resolve_proxy_config", lambda settings: None
    )
    monkeypatch.setattr(
        "cortex.stream.providers.youtube.YouTubeProvider._build_cookie_rotator",
        lambda self: None,
    )


def test_youtube_provider_start_resolves_url_and_starts_ingest(
    patched_provider,
) -> None:
    provider = YouTubeProvider(
        "https://youtube.com/watch?v=abc", MediaBuffer(), StreamSettings()
    )
    asyncio.run(provider.start())

    assert provider.is_connected() is True
    assert provider._ingest is not None
    assert provider._ingest.url.startswith("https://cdn.example/1.m3u8")


def test_youtube_provider_stop_stops_ingest_and_cleanup(patched_provider) -> None:
    provider = YouTubeProvider(
        "https://youtube.com/watch?v=abc", MediaBuffer(), StreamSettings()
    )
    asyncio.run(provider.start())
    ingest = provider._ingest

    asyncio.run(provider.stop())

    assert ingest.stopped is True
    assert provider._cache.stopped is True
    assert provider.is_connected() is False


def test_youtube_provider_refresh_restarts_ingest_with_new_url(
    patched_provider,
) -> None:
    provider = YouTubeProvider(
        "https://youtube.com/watch?v=abc", MediaBuffer(), StreamSettings()
    )
    asyncio.run(provider.start())

    provider._cache.emit_refresh(
        "https://youtube.com/watch?v=abc", "https://cdn.example/2.m3u8?expire=999999"
    )

    assert provider._ingest.url == "https://cdn.example/2.m3u8?expire=999999"


def test_youtube_provider_failed_resolution_raises(patched_provider) -> None:
    provider = YouTubeProvider("bad", MediaBuffer(), StreamSettings())
    with pytest.raises(StreamResolutionError):
        asyncio.run(provider.start())


def test_youtube_provider_reports_connected_correctly(patched_provider) -> None:
    provider = YouTubeProvider(
        "https://youtube.com/watch?v=abc", MediaBuffer(), StreamSettings()
    )
    assert provider.is_connected() is False
    asyncio.run(provider.start())
    assert provider.is_connected() is True


def test_rate_limit_detection_includes_bot_checks() -> None:
    assert _is_rate_limited_error("please confirm you are not a bot") is True
    assert _is_rate_limited_error("youtube says not a bot check failed") is True


def test_codec_extraction_falls_back_to_requested_formats() -> None:
    info = {
        "vcodec": None,
        "requested_formats": [
            {"acodec": "mp4a.40.2"},
            {"vcodec": "avc1.64001f"},
        ],
    }
    assert _extract_codec(info) == "h264"
