from __future__ import annotations

import asyncio
import time

from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.ffmpeg_http import FfmpegHttpIngest


class FakeProcess:
    def __init__(self):
        self._poll_count = 0

    def poll(self):
        self._poll_count += 1
        return 1  # Always report exited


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

    def read_chunk(self) -> bytes:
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
