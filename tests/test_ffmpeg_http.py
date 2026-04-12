from __future__ import annotations

import asyncio
import time

from cortex.stream.config import StreamSettings
from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.ffmpeg_http import (
    FfmpegHttpIngest,
    _default_http_headers_for_url,
    _merge_http_headers,
)


class FakeProcess:
    def __init__(self, exit_code=1):
        self._poll_count = 0
        self._exit_code = exit_code

    def poll(self):
        self._poll_count += 1
        return self._exit_code


class FakeWorker:
    instances = []

    def __init__(self, stream_url, cmd_builder=None, subprocess_env=None):
        del cmd_builder, subprocess_env
        self.stream_url = stream_url
        self.process = FakeProcess()
        self.started = False
        self.stopped = False
        FakeWorker.instances.append(self)

    def start(self) -> None:
        self.started = True

    def read_chunk(self, timeout_seconds=None) -> bytes:
        del timeout_seconds
        return b""

    def stop(self) -> None:
        self.stopped = True


def test_http_ingest_restarts_when_ffmpeg_exits(monkeypatch) -> None:
    FakeWorker.instances.clear()
    monkeypatch.setattr(
        "cortex.stream.providers.ffmpeg_http.FfmpegDemuxWorker", FakeWorker
    )
    ingest = FfmpegHttpIngest("https://cdn.example/live.m3u8", MediaBuffer())

    asyncio.run(ingest.start())
    time.sleep(1.0)  # Give time for restart cycle

    # Should have created multiple workers (original + at least 1 restart)
    assert len(FakeWorker.instances) >= 2, (
        f"Expected restart but only {len(FakeWorker.instances)} worker(s) created"
    )
    # First worker should have been stopped before restart
    assert FakeWorker.instances[0].stopped is True
    asyncio.run(ingest.stop())


class IdleWorker(FakeWorker):
    def __init__(self, stream_url, cmd_builder=None, subprocess_env=None):
        super().__init__(
            stream_url, cmd_builder=cmd_builder, subprocess_env=subprocess_env
        )
        self.process = FakeProcess(exit_code=None)


def test_http_ingest_restarts_when_ffmpeg_stalls(monkeypatch) -> None:
    IdleWorker.instances.clear()
    monkeypatch.setattr(
        "cortex.stream.providers.ffmpeg_http.FfmpegDemuxWorker", IdleWorker
    )
    ingest = FfmpegHttpIngest(
        "https://cdn.example/live.m3u8",
        MediaBuffer(),
        settings=StreamSettings(stream_ingest_idle_timeout_seconds=0.1),
    )

    asyncio.run(ingest.start())
    time.sleep(0.8)

    assert len(IdleWorker.instances) >= 2, (
        f"Expected stall restart but only {len(IdleWorker.instances)} worker(s) created"
    )
    assert IdleWorker.instances[0].stopped is True
    asyncio.run(ingest.stop())


def test_default_headers_include_browser_user_agent() -> None:
    headers = _default_http_headers_for_url(
        "https://cdn.example.com/D3/89_West_River_St_PLA89_NB.stream/playlist.m3u8"
    )

    assert "User-Agent: Mozilla/5.0" in headers
    assert "Referer" not in headers


def test_explicit_headers_override_default_http_headers() -> None:
    merged = _merge_http_headers(
        _default_http_headers_for_url("https://cdn.example.com/stream.m3u8"),
        "User-Agent: CustomAgent/1.0\r\nX-Test: true\r\n",
    )

    assert merged is not None
    assert "User-Agent: CustomAgent/1.0\r\n" in merged
    assert "X-Test: true\r\n" in merged
