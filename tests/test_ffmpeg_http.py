from __future__ import annotations

import asyncio
import time

from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.ffmpeg_http import FfmpegHttpIngest


class FakeProcess:
    def poll(self):
        return 1


class FakeWorker:
    def __init__(self, stream_url, cmd_builder=None, subprocess_env=None):
        del cmd_builder, subprocess_env
        self.stream_url = stream_url
        self.process = FakeProcess()
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def read_chunk(self) -> bytes:
        return b""

    def stop(self) -> None:
        self.stopped = True


def test_http_ingest_reports_disconnected_when_ffmpeg_exits(monkeypatch) -> None:
    monkeypatch.setattr("cortex.stream.providers.ffmpeg_http.FfmpegDemuxWorker", FakeWorker)
    ingest = FfmpegHttpIngest("https://cdn.example/live.m3u8", MediaBuffer())

    asyncio.run(ingest.start())
    time.sleep(0.1)

    assert ingest.is_connected() is False
    asyncio.run(ingest.stop())
