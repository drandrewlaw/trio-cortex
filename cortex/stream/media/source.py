from __future__ import annotations

import asyncio
import threading
import time

import numpy as np

from cortex.stream.exceptions import FrameCaptureError
from cortex.stream.media.decode import decode_one_frame_blocking, remux_clip_from_mpegts
from cortex.stream.metrics import record_frame_received, update_buffer_bytes
from cortex.stream.media.ring_buffer import CompressedRingBuffer


class MediaBuffer:
    """Shared compressed media buffer used by stream providers and consumers."""

    def __init__(
        self,
        max_seconds: float = 15.0,
        max_bytes: int = 8_000_000,
        *,
        session_id: str | None = None,
        provider_type: str | None = None,
    ) -> None:
        self._ring = CompressedRingBuffer(max_seconds=max_seconds, max_bytes=max_bytes)
        self._consumer_count = 0
        self._lock = threading.Lock()
        self._frame_width = 1280
        self._frame_height = 720
        self._session_id = session_id
        self._provider_type = provider_type

    def append(self, payload: bytes, captured_at: float, is_keyframe: bool) -> None:
        self._ring.append(payload, captured_at=captured_at, is_keyframe=is_keyframe)
        if self._provider_type is not None:
            record_frame_received(self._provider_type)
        if self._session_id is not None:
            total_bytes, _, _ = self._ring.snapshot()
            update_buffer_bytes(self._session_id, total_bytes)

    # Minimum payload size for ffmpeg to probe codec parameters.
    _MIN_DECODABLE_BYTES = 32 * 1024

    def _current_payload(self, duration_seconds: float) -> bytes:
        gop = self._ring.slice_latest_gop()
        if gop and len(gop) >= self._MIN_DECODABLE_BYTES:
            return gop
        # GOP too small or missing — use a wider time window so ffmpeg gets
        # enough MPEG-TS data (PAT/PMT/SPS/PPS) to probe codec parameters.
        wider = self._ring.slice_last_seconds(
            duration_seconds=duration_seconds,
            align_to_keyframe=True,
        )
        # Prefer the wider slice if it has more data; otherwise use whatever
        # we have (even a small GOP is worth trying).
        if len(wider) >= len(gop or b""):
            return wider
        return gop or b""

    async def get_frame(self, timeout_seconds: float = 10.0) -> tuple[np.ndarray, float] | None:
        deadline = time.monotonic() + timeout_seconds
        last_error: FrameCaptureError | None = None

        while True:
            payload = self._current_payload(duration_seconds=3.0)
            if payload:
                remaining_for_decode = deadline - time.monotonic()
                if remaining_for_decode <= 0:
                    if last_error is not None:
                        raise last_error
                    return None
                _, _, last_ts = self._ring.snapshot()
                try:
                    frame = await asyncio.to_thread(
                        decode_one_frame_blocking,
                        payload,
                        width=self._frame_width,
                        height=self._frame_height,
                        timeout_seconds=min(
                            timeout_seconds,
                            max(remaining_for_decode, 0.5),
                        ),
                    )
                    return frame, last_ts if last_ts is not None else time.monotonic()
                except FrameCaptureError as exc:
                    last_error = exc

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if last_error is not None:
                    raise last_error
                return None
            await asyncio.sleep(min(0.05, remaining))

    async def capture_clip(self, duration_seconds: float) -> bytes | None:
        effective_duration = max(duration_seconds, 0.0)
        if effective_duration <= 0:
            return None

        payload = self._ring.slice_last_seconds(
            duration_seconds=effective_duration,
            align_to_keyframe=True,
        )
        if not payload:
            return None
        timeout = max(1.0, effective_duration + 1.0)
        return await remux_clip_from_mpegts(payload, timeout_seconds=timeout)

    async def get_clip(self, duration_seconds: float) -> bytes | None:
        return await self.capture_clip(duration_seconds)

    def snapshot(self) -> tuple[int, float | None, float | None]:
        return self._ring.snapshot()

    def attach(self) -> None:
        with self._lock:
            self._consumer_count += 1

    def detach(self) -> None:
        with self._lock:
            if self._consumer_count == 0:
                return
            self._consumer_count -= 1

    @property
    def consumer_count(self) -> int:
        with self._lock:
            return self._consumer_count

    def is_active(self) -> bool:
        total_bytes, _, _ = self._ring.snapshot()
        return total_bytes > 0

    async def release(self) -> None:
        self.detach()
