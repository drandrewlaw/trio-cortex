from __future__ import annotations

import asyncio
import contextlib
import subprocess

import numpy as np

from cortex.stream.exceptions import FrameCaptureError


async def _communicate_with_timeout(
    process: asyncio.subprocess.Process,
    payload: bytes,
    *,
    timeout_seconds: float,
    timeout_message: str,
) -> tuple[bytes, bytes]:
    try:
        return await asyncio.wait_for(
            process.communicate(payload),
            timeout=timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        await process.communicate()
        raise FrameCaptureError(timeout_message) from exc


def build_decode_one_frame_cmd(
    width: int,
    height: int,
    *,
    input_format: str = "mpegts",
) -> list[str]:
    return [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-probesize",
        "131072",
        "-analyzeduration",
        "0",
        "-f",
        input_format,
        "-i",
        "pipe:0",
        "-vframes",
        "1",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]


def build_remux_clip_cmd(*, input_format: str = "mpegts") -> list[str]:
    return [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        input_format,
        "-i",
        "pipe:0",
        "-c:v",
        "copy",
        "-an",
        "-movflags",
        "frag_keyframe+empty_moov",
        "-f",
        "mp4",
        "pipe:1",
    ]


async def decode_one_frame_from_mpegts(
    payload: bytes,
    *,
    width: int,
    height: int,
    timeout_seconds: float,
    input_format: str = "mpegts",
) -> np.ndarray:
    if not payload:
        raise FrameCaptureError("Cannot decode frame from empty payload")

    process = await asyncio.create_subprocess_exec(
        *build_decode_one_frame_cmd(
            width=width, height=height, input_format=input_format
        ),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await _communicate_with_timeout(
        process,
        payload,
        timeout_seconds=timeout_seconds,
        timeout_message=f"Timed out decoding frame after {timeout_seconds}s",
    )

    if process.returncode != 0:
        msg = stderr.decode(errors="replace")[-200:]
        raise FrameCaptureError(f"ffmpeg one-shot decode failed: {msg}")

    expected = width * height * 3
    if len(stdout) != expected:
        raise FrameCaptureError(
            f"ffmpeg returned unexpected raw frame byte size: expected {expected}, got {len(stdout)}"
        )

    return np.frombuffer(stdout, dtype=np.uint8).reshape((height, width, 3))


async def remux_clip_from_mpegts(
    payload: bytes,
    *,
    timeout_seconds: float,
    input_format: str = "mpegts",
) -> bytes:
    if not payload:
        raise FrameCaptureError("Cannot remux clip from empty payload")

    process = await asyncio.create_subprocess_exec(
        *build_remux_clip_cmd(input_format=input_format),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await _communicate_with_timeout(
        process,
        payload,
        timeout_seconds=timeout_seconds,
        timeout_message=f"Timed out remuxing clip after {timeout_seconds}s",
    )

    if process.returncode != 0:
        msg = stderr.decode(errors="replace")[-200:]
        raise FrameCaptureError(f"ffmpeg remux failed: {msg}")
    if not stdout:
        raise FrameCaptureError("ffmpeg returned an empty remuxed clip")
    return stdout


def decode_one_frame_blocking(
    payload: bytes,
    *,
    width: int,
    height: int,
    timeout_seconds: float,
    input_format: str = "mpegts",
) -> np.ndarray:
    if not payload:
        raise FrameCaptureError("Cannot decode frame from empty payload")

    process = subprocess.Popen(
        build_decode_one_frame_cmd(
            width=width, height=height, input_format=input_format
        ),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        stdout, stderr = process.communicate(payload, timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        process.kill()
        process.communicate()
        raise FrameCaptureError(
            f"Timed out decoding frame after {timeout_seconds}s"
        ) from exc

    if process.returncode != 0:
        msg = stderr.decode(errors="replace")[-200:]
        raise FrameCaptureError(f"ffmpeg one-shot decode failed: {msg}")

    expected = width * height * 3
    if len(stdout) != expected:
        raise FrameCaptureError(
            f"ffmpeg returned unexpected raw frame byte size: expected {expected}, got {len(stdout)}"
        )

    return np.frombuffer(stdout, dtype=np.uint8).reshape((height, width, 3)).copy()
