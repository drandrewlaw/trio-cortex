from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading


@dataclass(slots=True)
class CompressedChunk:
    """Compressed payload metadata stored in the rolling ring buffer."""

    payload: bytes
    captured_at: float
    is_keyframe: bool
    start_offset: int
    end_offset: int


class CompressedRingBuffer:
    """Thread-safe rolling buffer for compressed stream chunks."""

    def __init__(self, max_seconds: float, max_bytes: int) -> None:
        if max_seconds <= 0:
            raise ValueError("max_seconds must be > 0")
        if max_bytes <= 0:
            raise ValueError("max_bytes must be > 0")

        self._max_seconds = max_seconds
        self._max_bytes = max_bytes
        self._chunks: deque[CompressedChunk] = deque()
        self._total_bytes = 0
        self._next_offset = 0
        self._lock = threading.Lock()

    def append(self, payload: bytes, captured_at: float, is_keyframe: bool) -> None:
        """Append a compressed payload chunk to the rolling buffer."""
        if not payload:
            return

        chunk_len = len(payload)
        with self._lock:
            chunk = CompressedChunk(
                payload=payload,
                captured_at=captured_at,
                is_keyframe=is_keyframe,
                start_offset=self._next_offset,
                end_offset=self._next_offset + chunk_len,
            )
            self._chunks.append(chunk)
            self._total_bytes += chunk_len
            self._next_offset += chunk_len
            self._evict_locked(latest_captured_at=captured_at)

    def slice_last_seconds(self, duration_seconds: float, align_to_keyframe: bool) -> bytes:
        """Return compressed payload for the trailing time window."""
        if duration_seconds <= 0:
            return b""

        with self._lock:
            if not self._chunks:
                return b""
            chunks = list(self._chunks)
            end_at = chunks[-1].captured_at

        start_at = end_at - duration_seconds
        return _slice_chunks_by_time(
            chunks=chunks,
            start_at=start_at,
            end_at=end_at,
            align_to_keyframe=align_to_keyframe,
        )

    def slice_by_time(self, start_at: float, end_at: float, align_to_keyframe: bool) -> bytes:
        """Return compressed payload bytes within the requested time range."""
        if end_at < start_at:
            return b""

        with self._lock:
            chunks = list(self._chunks)

        return _slice_chunks_by_time(
            chunks=chunks,
            start_at=start_at,
            end_at=end_at,
            align_to_keyframe=align_to_keyframe,
        )

    def slice_latest_gop(self) -> bytes:
        """Return payload from the most recent keyframe to the buffer end."""
        with self._lock:
            if not self._chunks:
                return b""
            chunks = list(self._chunks)

        last_kf_idx: int | None = None
        for idx in range(len(chunks) - 1, -1, -1):
            if chunks[idx].is_keyframe:
                last_kf_idx = idx
                break

        if last_kf_idx is None:
            return b""

        return b"".join(c.payload for c in chunks[last_kf_idx:])

    def copy_chunks(self) -> list[CompressedChunk]:
        """Return a shallow copy of buffered chunks in capture order."""
        with self._lock:
            return list(self._chunks)

    def clear(self) -> None:
        """Drop all buffered chunks and reset accounting state."""
        with self._lock:
            self._chunks.clear()
            self._total_bytes = 0
            self._next_offset = 0

    def snapshot(self) -> tuple[int, float | None, float | None]:
        """Return `(bytes, first_ts, last_ts)` for observability and tests."""
        with self._lock:
            if not self._chunks:
                return 0, None, None
            return (
                self._total_bytes,
                self._chunks[0].captured_at,
                self._chunks[-1].captured_at,
            )

    def _evict_locked(self, latest_captured_at: float) -> None:
        cutoff = latest_captured_at - self._max_seconds
        while self._chunks:
            first = self._chunks[0]
            if first.captured_at >= cutoff and self._total_bytes <= self._max_bytes:
                break
            removed = self._chunks.popleft()
            self._total_bytes -= len(removed.payload)


def _slice_chunks_by_time(
    *,
    chunks: list[CompressedChunk],
    start_at: float,
    end_at: float,
    align_to_keyframe: bool,
) -> bytes:
    if not chunks:
        return b""

    window_indexes = [
        idx
        for idx, chunk in enumerate(chunks)
        if start_at <= chunk.captured_at <= end_at
    ]
    if not window_indexes:
        return b""

    start_idx = window_indexes[0]
    if align_to_keyframe:
        keyframe_idx = next(
            (
                idx
                for idx in range(start_idx, -1, -1)
                if chunks[idx].is_keyframe and chunks[idx].captured_at >= start_at
            ),
            None,
        )
        if keyframe_idx is None:
            keyframe_idx = next(
                (
                    idx
                    for idx in range(start_idx, -1, -1)
                    if chunks[idx].is_keyframe
                ),
                None,
            )
        if keyframe_idx is not None:
            start_idx = keyframe_idx

    end_idx = window_indexes[-1]
    return b"".join(chunks[idx].payload for idx in range(start_idx, end_idx + 1))
