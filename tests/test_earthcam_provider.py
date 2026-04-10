from __future__ import annotations

import asyncio

from cortex.stream.config import StreamSettings
from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.earthcam import EarthCamIngestProvider


class FakeIngest:
    def __init__(self, url, media_buffer, settings=None, headers=None):
        self.url = url
        self.media_buffer = media_buffer
        self.settings = settings
        self.headers = headers
        self.started = False
        self.stopped = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True
        self.started = False

    def refresh_url(self, url: str) -> None:
        self.url = url

    def is_connected(self) -> bool:
        return self.started and not self.stopped


def test_earthcam_provider_constructor_does_not_fetch_stream_url(monkeypatch) -> None:
    calls = {"count": 0}

    def fake_fetch_stream_url(key: str) -> str:
        calls["count"] += 1
        return f"https://earthcam.example/{key}/index.m3u8?token=abc"

    monkeypatch.setattr("earthcam_proxy.fetch_stream_url", fake_fetch_stream_url)
    monkeypatch.setattr("cortex.stream.providers.earthcam.FfmpegHttpIngest", FakeIngest)

    provider = EarthCamIngestProvider("timessquare", MediaBuffer(), StreamSettings())

    assert calls["count"] == 0
    assert provider.stream_url is None
    assert provider.is_connected() is False


def test_earthcam_provider_start_fetches_url_and_starts_ingest(monkeypatch) -> None:
    calls = {"count": 0}

    def fake_fetch_stream_url(key: str) -> str:
        calls["count"] += 1
        return f"https://earthcam.example/{key}/index.m3u8?token=abc"

    monkeypatch.setattr("earthcam_proxy.fetch_stream_url", fake_fetch_stream_url)
    monkeypatch.setattr("cortex.stream.providers.earthcam.FfmpegHttpIngest", FakeIngest)

    provider = EarthCamIngestProvider("timessquare", MediaBuffer(), StreamSettings())

    asyncio.run(provider.start())

    assert calls["count"] == 1
    assert (
        provider.stream_url
        == "https://earthcam.example/timessquare/index.m3u8?token=abc"
    )
    assert provider._provider is not None
    assert provider._provider.started is True
    assert provider.is_connected() is True

    asyncio.run(provider.stop())
