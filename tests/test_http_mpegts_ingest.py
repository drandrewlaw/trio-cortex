from __future__ import annotations

import asyncio

import pytest

from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.http_mpegts_ingest import HttpMpegtsIngestProvider


class FakeRequest:
    def __init__(self, chunks, exc: Exception | None = None):
        self._chunks = list(chunks)
        self._exc = exc

    async def stream(self):
        for chunk in self._chunks:
            yield chunk
        if self._exc is not None:
            raise self._exc


def test_http_mpegts_provider_appends_chunks_and_marks_connected(monkeypatch) -> None:
    monkeypatch.setattr(
        "cortex.stream.providers.http_mpegts_ingest.mpegts_contains_decodable_keyframe",
        lambda payload: payload.endswith(b"\x47"),
    )
    buffer = MediaBuffer()
    connected = []
    provider = HttpMpegtsIngestProvider(
        FakeRequest([b"\x47" * 188, b"\x47" * 188]),
        buffer,
        on_first_payload=lambda: connected.append("active"),
    )

    async def run():
        await provider.start()
        await provider.wait()

    asyncio.run(run())
    total_bytes, _, _ = buffer.snapshot()
    assert total_bytes == 376
    assert connected == ["active"]
    assert provider.is_connected() is True


def test_http_mpegts_provider_times_out_idle_stream() -> None:
    class IdleRequest:
        async def stream(self):
            await asyncio.sleep(0.05)
            if False:
                yield b""

    provider = HttpMpegtsIngestProvider(
        IdleRequest(),
        MediaBuffer(),
        idle_timeout_seconds=0.01,
    )

    async def run():
        await provider.start()
        with pytest.raises(TimeoutError, match="idle timeout"):
            await provider.wait()

    asyncio.run(run())


def test_http_mpegts_provider_propagates_stream_failure() -> None:
    provider = HttpMpegtsIngestProvider(
        FakeRequest([b"\x47" * 188], exc=RuntimeError("boom")),
        MediaBuffer(),
    )

    async def run():
        await provider.start()
        with pytest.raises(RuntimeError, match="boom"):
            await provider.wait()

    asyncio.run(run())


def test_http_mpegts_provider_respects_bounded_media_buffer() -> None:
    buffer = MediaBuffer(max_bytes=188, max_seconds=60.0)
    provider = HttpMpegtsIngestProvider(
        FakeRequest([b"\x47" * 188, b"\x48" * 188, b"\x49" * 188]),
        buffer,
    )

    async def run():
        await provider.start()
        await provider.wait()

    asyncio.run(run())
    total_bytes, _, _ = buffer.snapshot()
    assert total_bytes <= 188
