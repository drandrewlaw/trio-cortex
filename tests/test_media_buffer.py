from __future__ import annotations

import asyncio
import threading

import numpy as np

from cortex.stream.media.ring_buffer import CompressedRingBuffer
from cortex.stream.media.source import MediaBuffer


def run(coro):
    return asyncio.run(coro)


def test_snapshot_reports_bytes_and_timestamps() -> None:
    buffer = MediaBuffer(max_seconds=15.0, max_bytes=100)
    buffer.append(b"abc", captured_at=1.0, is_keyframe=True)
    buffer.append(b"de", captured_at=2.0, is_keyframe=False)

    total_bytes, first_ts, last_ts = buffer.snapshot()
    assert total_bytes == 5
    assert first_ts == 1.0
    assert last_ts == 2.0


def test_time_based_eviction() -> None:
    ring = CompressedRingBuffer(max_seconds=15.0, max_bytes=1000)
    for idx in range(20):
        ring.append(
            f"{idx}".encode(), captured_at=float(idx), is_keyframe=(idx % 5 == 0)
        )

    total_bytes, first_ts, last_ts = ring.snapshot()
    assert first_ts == 4.0
    assert last_ts == 19.0
    assert total_bytes > 0


def test_byte_based_eviction() -> None:
    ring = CompressedRingBuffer(max_seconds=60.0, max_bytes=10)
    ring.append(b"12345", captured_at=1.0, is_keyframe=True)
    ring.append(b"67890", captured_at=2.0, is_keyframe=False)
    ring.append(b"abc", captured_at=3.0, is_keyframe=False)

    total_bytes, first_ts, last_ts = ring.snapshot()
    assert total_bytes <= 10
    assert first_ts == 2.0
    assert last_ts == 3.0


def test_slice_latest_gop_returns_from_last_keyframe() -> None:
    ring = CompressedRingBuffer(max_seconds=60.0, max_bytes=1000)
    ring.append(b"A", captured_at=1.0, is_keyframe=True)
    ring.append(b"B", captured_at=2.0, is_keyframe=False)
    ring.append(b"C", captured_at=3.0, is_keyframe=True)
    ring.append(b"D", captured_at=4.0, is_keyframe=False)

    assert ring.slice_latest_gop() == b"CD"


def test_slice_by_time_aligns_to_keyframe() -> None:
    ring = CompressedRingBuffer(max_seconds=60.0, max_bytes=1000)
    ring.append(b"A", captured_at=1.0, is_keyframe=True)
    ring.append(b"B", captured_at=2.0, is_keyframe=False)
    ring.append(b"C", captured_at=3.0, is_keyframe=True)
    ring.append(b"D", captured_at=4.0, is_keyframe=False)

    assert ring.slice_by_time(3.5, 4.0, align_to_keyframe=True) == b"CD"


def test_get_frame_returns_decoded_frame(monkeypatch) -> None:
    buffer = MediaBuffer(max_seconds=15.0, max_bytes=1000)
    buffer.append(b"key", captured_at=5.0, is_keyframe=True)
    fake_frame = np.zeros((2, 2, 3), dtype=np.uint8)

    def fake_decode(*args, **kwargs):
        return fake_frame

    monkeypatch.setattr(
        "cortex.stream.media.source.decode_one_frame_blocking", fake_decode
    )

    frame, ts = run(buffer.get_frame())
    assert np.array_equal(frame, fake_frame)
    assert ts == 5.0


def test_capture_clip_returns_bytes(monkeypatch) -> None:
    buffer = MediaBuffer(max_seconds=15.0, max_bytes=1000)
    buffer.append(b"key", captured_at=1.0, is_keyframe=True)
    buffer.append(b"tail", captured_at=2.0, is_keyframe=False)

    async def fake_remux(
        payload: bytes, *, timeout_seconds: float, input_format: str = "mpegts"
    ) -> bytes:
        assert payload == b"keytail"
        assert timeout_seconds >= 3.0
        return b"clip"

    monkeypatch.setattr("cortex.stream.media.source.remux_clip_from_mpegts", fake_remux)

    assert run(buffer.capture_clip(2.0)) == b"clip"


def test_thread_safety_under_concurrent_append_and_read() -> None:
    buffer = MediaBuffer(max_seconds=15.0, max_bytes=10_000)
    stop_event = threading.Event()
    errors: list[Exception] = []

    def writer() -> None:
        try:
            captured_at = 0.0
            while not stop_event.is_set():
                buffer.append(
                    b"x" * 10,
                    captured_at=captured_at,
                    is_keyframe=(int(captured_at) % 5 == 0),
                )
                captured_at += 0.01
        except Exception as exc:
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(200):
                buffer.snapshot()
                buffer._ring.slice_last_seconds(1.0, align_to_keyframe=True)
        except Exception as exc:
            errors.append(exc)

    writer_thread = threading.Thread(target=writer)
    reader_thread = threading.Thread(target=reader)

    writer_thread.start()
    reader_thread.start()
    reader_thread.join(timeout=2.0)
    stop_event.set()
    writer_thread.join(timeout=2.0)

    assert not errors
    assert not reader_thread.is_alive()
    assert not writer_thread.is_alive()
