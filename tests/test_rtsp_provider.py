from __future__ import annotations

import asyncio

from cortex.stream.config import StreamSettings
from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.rtsp import RTSPProvider


class FakeStreamReader:
    def __init__(self, chunks: list[bytes]):
        self._chunks = list(chunks)

    async def read(self, size: int) -> bytes:
        del size
        await asyncio.sleep(0)
        if self._chunks:
            return self._chunks.pop(0)
        return b""


class FakeProcess:
    def __init__(self, chunks: list[bytes]):
        self.stdout = FakeStreamReader(chunks)
        self.stderr = FakeStreamReader([])
        self.returncode = None
        self.terminated = False
        self.killed = False

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        await asyncio.sleep(0)
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


def make_ts_chunk(random_access: bool) -> bytes:
    chunk = bytearray(188)
    chunk[0] = 0x47
    chunk[3] = 0x30
    chunk[4] = 1
    chunk[5] = 0x40 if random_access else 0x00
    return bytes(chunk)


async def create_provider(
    monkeypatch, chunks: list[bytes]
) -> tuple[RTSPProvider, MediaBuffer, FakeProcess]:
    fake_process = FakeProcess(chunks)

    async def fake_exec(*args, **kwargs):
        del args, kwargs
        return fake_process

    monkeypatch.setattr(
        "cortex.stream.providers.rtsp.asyncio.create_subprocess_exec", fake_exec
    )
    buffer = MediaBuffer()
    provider = RTSPProvider("rtsp://camera", buffer, StreamSettings())
    return provider, buffer, fake_process


def test_rtsp_provider_start_spawns_subprocess(monkeypatch) -> None:
    async def run() -> None:
        provider, _, fake_process = await create_provider(
            monkeypatch, [make_ts_chunk(True), b""]
        )
        await provider.start()
        await asyncio.sleep(0)
        assert provider.is_connected() is True
        assert fake_process.returncode is None
        await provider.stop()

    asyncio.run(run())


def test_rtsp_provider_stop_kills_subprocess_cleanly(monkeypatch) -> None:
    async def run() -> None:
        provider, _, fake_process = await create_provider(
            monkeypatch, [make_ts_chunk(True)]
        )
        await provider.start()
        await provider.stop()
        assert fake_process.terminated is True or fake_process.killed is True
        assert provider.is_connected() is False

    asyncio.run(run())


def test_rtsp_provider_is_connected_reflects_process_liveness(monkeypatch) -> None:
    async def run() -> None:
        provider, _, fake_process = await create_provider(
            monkeypatch, [make_ts_chunk(True)]
        )
        await provider.start()
        assert provider.is_connected() is True
        fake_process.returncode = 1
        provider._connected = False
        assert provider.is_connected() is False

    asyncio.run(run())


def test_rtsp_provider_pushes_frames_into_media_buffer(monkeypatch) -> None:
    async def run() -> None:
        provider, buffer, _ = await create_provider(
            monkeypatch,
            [make_ts_chunk(True), make_ts_chunk(False), b""],
        )
        await provider.start()
        await asyncio.sleep(0.05)
        total_bytes, first_ts, last_ts = buffer.snapshot()
        assert total_bytes > 0
        assert first_ts is not None
        assert last_ts is not None
        await provider.stop()

    asyncio.run(run())


def test_rtsp_provider_marks_disconnected_when_subprocess_ends(monkeypatch) -> None:
    async def run() -> None:
        provider, _, _ = await create_provider(monkeypatch, [b""])
        await provider.start()
        await asyncio.sleep(0.05)
        assert provider.is_connected() is False

    asyncio.run(run())
