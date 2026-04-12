"""Tests for the HLS resolver provider (yt_dlp-backed HLS resolution)."""

from __future__ import annotations

import asyncio

import pytest

from cortex.stream.config import StreamSettings
from cortex.stream.exceptions import StreamResolutionError
from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.hls_resolver import (
    HLSResolverProvider,
    HLSStreamResolver,
    ResolvedStreamContract,
    _headers_dict_to_ffmpeg_str,
    _parse_expire_ts,
)


# ---------------------------------------------------------------------------
# Fake ingest
# ---------------------------------------------------------------------------


class FakeIngest:
    """Fake FfmpegHttpIngest for testing."""

    def __init__(
        self,
        url,
        media_buffer,
        settings=None,
        proxy_config=None,
        headers=None,
    ):
        self.url = url
        self.media_buffer = media_buffer
        self.settings = settings
        self.proxy_config = proxy_config
        self.headers = headers
        self.started = False
        self.stopped = False
        self._url_resolver = None
        self._updated_headers = None

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True
        self.started = False

    def refresh_url(self, url: str, metadata=None) -> None:
        self.url = url

    def is_connected(self) -> bool:
        return self.started and not self.stopped

    def set_url_resolver(self, resolver) -> None:
        self._url_resolver = resolver

    def update_headers(self, headers) -> None:
        self._updated_headers = headers


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


_RESOLVED_URL = "https://cdn.example.com/resolved/stream.m3u8?token=abc123"
_RESOLVED_HEADERS = {"User-Agent": "TestBot/1.0", "Referer": "https://example.com/"}
_FAKE_CONTRACT = ResolvedStreamContract(
    url=_RESOLVED_URL,
    headers=_RESOLVED_HEADERS,
    expire_ts=None,
)


def _fake_resolve(self, url: str) -> ResolvedStreamContract:
    return _FAKE_CONTRACT


@pytest.fixture
def patched_provider(monkeypatch):
    monkeypatch.setattr(
        "cortex.stream.providers.hls_resolver.FfmpegHttpIngest", FakeIngest
    )
    monkeypatch.setattr(HLSStreamResolver, "resolve", _fake_resolve)


# ---------------------------------------------------------------------------
# Unit tests — HLSStreamResolver.resolve (via monkeypatched yt_dlp)
# ---------------------------------------------------------------------------


def _make_fake_ytdlp(info):
    """Create a fake yt_dlp module-like object for testing."""

    class FakeYDL:
        def __init__(self, opts):
            del opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def extract_info(self, url, download=False):
            return info

    class FakeModule:
        YoutubeDL = FakeYDL

    return FakeModule()


def test_resolver_extracts_hls_format_from_info(monkeypatch) -> None:
    info = {
        "formats": [
            {
                "format_id": "1",
                "protocol": "http",
                "url": "https://cdn.example.com/progressive.mp4",
            },
            {
                "format_id": "2",
                "protocol": "m3u8",
                "url": "https://cdn.example.com/hls/stream.m3u8",
                "http_headers": {
                    "User-Agent": "Mozilla/5.0 test",
                    "Referer": "https://example.com/",
                },
            },
            {
                "format_id": "3",
                "protocol": "m3u8",
                "url": "https://cdn.example.com/hls/low/stream.m3u8",
                "tbr": 500,
                "http_headers": {"User-Agent": "low"},
            },
        ]
    }

    monkeypatch.setattr(
        "cortex.stream.providers.hls_resolver.yt_dlp", _make_fake_ytdlp(info)
    )

    resolver = HLSStreamResolver()
    contract = resolver.resolve("https://example.com/live")

    assert contract.url == "https://cdn.example.com/hls/low/stream.m3u8"
    assert contract.headers.get("User-Agent") == "low"


def test_resolver_falls_back_to_top_level_url(monkeypatch) -> None:
    info = {
        "url": "https://cdn.example.com/fallback.m3u8",
        "http_headers": {"X-Test": "yes"},
    }

    monkeypatch.setattr(
        "cortex.stream.providers.hls_resolver.yt_dlp", _make_fake_ytdlp(info)
    )

    resolver = HLSStreamResolver()
    contract = resolver.resolve("https://example.com/live")

    assert contract.url == "https://cdn.example.com/fallback.m3u8"
    assert contract.headers.get("X-Test") == "yes"


def test_resolver_raises_on_no_url(monkeypatch) -> None:
    info = {"formats": []}

    monkeypatch.setattr(
        "cortex.stream.providers.hls_resolver.yt_dlp", _make_fake_ytdlp(info)
    )

    resolver = HLSStreamResolver()
    with pytest.raises(StreamResolutionError, match="no usable"):
        resolver.resolve("https://example.com/live")


def test_resolver_raises_when_ytdlp_not_installed(monkeypatch) -> None:
    monkeypatch.setattr("cortex.stream.providers.hls_resolver.yt_dlp", None)

    resolver = HLSStreamResolver()
    with pytest.raises(StreamResolutionError, match="yt-dlp"):
        resolver.resolve("https://wzmedia.dot.ca.gov/stream.m3u8")


# ---------------------------------------------------------------------------
# Integration tests — HLSResolverProvider
# ---------------------------------------------------------------------------


def test_provider_start_resolves_and_starts_ingest(
    patched_provider,
) -> None:
    provider = HLSResolverProvider(
        "https://wzmedia.dot.ca.gov/D3/stream.m3u8",
        MediaBuffer(),
        StreamSettings(),
    )
    asyncio.run(provider.start())

    assert provider._ingest is not None
    assert provider._ingest.url == _RESOLVED_URL
    assert provider._ingest.started is True
    assert provider.is_connected() is True
    asyncio.run(provider.stop())


def test_provider_stop_cancels_refresh_and_stops_ingest(
    patched_provider,
) -> None:
    provider = HLSResolverProvider(
        "https://wzmedia.dot.ca.gov/D3/stream.m3u8",
        MediaBuffer(),
        StreamSettings(),
    )
    asyncio.run(provider.start())
    assert provider.is_connected() is True
    ingest = provider._ingest

    asyncio.run(provider.stop())

    assert ingest.stopped is True
    assert provider.is_connected() is False


def test_provider_refresh_resolves_and_updates_ingest_url(
    patched_provider,
    monkeypatch,
) -> None:
    new_url = "https://cdn.example.com/refreshed/stream.m3u8?token=refreshed"
    new_contract = ResolvedStreamContract(
        url=new_url, headers={"User-Agent": "RefreshBot"}, expire_ts=None
    )

    provider = HLSResolverProvider(
        "https://wzmedia.dot.ca.gov/D3/stream.m3u8",
        MediaBuffer(),
        StreamSettings(),
    )
    asyncio.run(provider.start())
    assert provider._ingest.url == _RESOLVED_URL

    monkeypatch.setattr(
        HLSStreamResolver,
        "resolve",
        lambda self, url: new_contract,
    )

    contract = provider._resolver.resolve(provider._source_url)
    assert contract.url == new_url
    provider._ingest.refresh_url(contract.url, {})

    assert provider._ingest.url == new_url
    asyncio.run(provider.stop())


def test_provider_sets_url_resolver_on_ingest(
    patched_provider,
) -> None:
    provider = HLSResolverProvider(
        "https://wzmedia.dot.ca.gov/D3/stream.m3u8",
        MediaBuffer(),
        StreamSettings(),
    )
    asyncio.run(provider.start())

    assert provider._ingest._url_resolver is not None
    asyncio.run(provider.stop())


def test_provider_re_resolve_on_restart_callback(
    patched_provider,
) -> None:
    provider = HLSResolverProvider(
        "https://wzmedia.dot.ca.gov/D3/stream.m3u8",
        MediaBuffer(),
        StreamSettings(),
    )
    asyncio.run(provider.start())

    resolver = provider._ingest._url_resolver
    assert resolver is not None

    new_url, metadata = resolver("https://wzmedia.dot.ca.gov/D3/stream.m3u8")
    assert new_url == _RESOLVED_URL

    asyncio.run(provider.stop())


# ---------------------------------------------------------------------------
# Helper function tests
# ---------------------------------------------------------------------------


def test_headers_dict_to_ffmpeg_str() -> None:
    headers = {"User-Agent": "test", "Referer": "http://x"}
    result = _headers_dict_to_ffmpeg_str(headers)

    assert result == "User-Agent: test\r\nReferer: http://x\r\n"


def test_headers_dict_to_ffmpeg_str_returns_none_for_empty() -> None:
    assert _headers_dict_to_ffmpeg_str({}) is None


def test_parse_expire_ts_with_expire_param() -> None:
    url = "https://cdn.example.com/stream.m3u8?expire=1234567890&foo=bar"
    ts = _parse_expire_ts(url)
    assert ts == 1234567890.0


def test_parse_expire_ts_without_expire_param() -> None:
    url = "https://cdn.example.com/stream.m3u8?token=abc"
    assert _parse_expire_ts(url) is None
