from __future__ import annotations

"""Legacy note:

WHIP/WebRTC was the earlier public ingest path. Trio now uses camera-scoped
HTTP MPEG-TS ingest for the active public upload interface because it works
with simple outbound HTTP transport and NAT-friendly edge deployment.

This module is retained only as legacy reference code and is not part of the active public ingest path.
"""

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
import time

from cortex.stream.whip.session import WhipPeerSession, get_whip_session

logger = logging.getLogger(__name__)

_WATCHDOG_INTERVAL_SECONDS = 10.0
_PLI_INTERVAL_SECONDS = 60.0
_DEGRADE_AFTER_SECONDS = 120.0
_NAL_TYPE_IDR = 5
_NAL_TYPE_SPS = 7
_NAL_TYPE_PPS = 8


def annexb_contains_decodable_keyframe(payload: bytes) -> bool:
    if len(payload) < 4:
        return False

    size = len(payload)
    idx = 0
    found_idr = False
    found_sps = False
    found_pps = False
    while True:
        start = payload.find(b"\x00\x00\x01", idx)
        if start == -1:
            return found_idr and found_sps and found_pps
        nal_start = start + 3
        if nal_start >= size:
            return found_idr and found_sps and found_pps
        nal_type = payload[nal_start] & 0x1F
        if nal_type == _NAL_TYPE_IDR:
            found_idr = True
        elif nal_type == _NAL_TYPE_SPS:
            found_sps = True
        elif nal_type == _NAL_TYPE_PPS:
            found_pps = True
        if found_idr and found_sps and found_pps:
            return True
        idx = nal_start + 1


@dataclass
class _KeyframeWatchdogState:
    last_keyframe_at: float | None = None
    degraded: bool = False


async def _watch_keyframe_health(
    session: WhipPeerSession,
    state: _KeyframeWatchdogState,
    *,
    interval_seconds: float = _WATCHDOG_INTERVAL_SECONDS,
    pli_after_seconds: float = _PLI_INTERVAL_SECONDS,
    degrade_after_seconds: float = _DEGRADE_AFTER_SECONDS,
) -> None:
    while True:
        await asyncio.sleep(interval_seconds)
        last_keyframe_at = state.last_keyframe_at
        if last_keyframe_at is None:
            continue

        age = time.monotonic() - last_keyframe_at
        if age >= pli_after_seconds:
            try:
                session.request_keyframe()
            except Exception:
                logger.warning(
                    "[WebRTC] Session %s watchdog failed requesting keyframe",
                    session.session_id,
                    exc_info=True,
                )

        state.degraded = age >= degrade_after_seconds


def _get_receiver_media_ssrc(receiver) -> int | None:
    active_ssrc = getattr(receiver, "_RTCRtpReceiver__active_ssrc", None)
    if not isinstance(active_ssrc, dict) or not active_ssrc:
        return None

    latest_ssrc: int | None = None
    latest_seen_at: datetime | None = None
    for ssrc, seen_at in active_ssrc.items():
        if not isinstance(ssrc, int) or not isinstance(seen_at, datetime):
            continue
        if latest_seen_at is None or seen_at > latest_seen_at:
            latest_ssrc = ssrc
            latest_seen_at = seen_at
    return latest_ssrc


async def _request_pli(receiver, session_id: str) -> None:
    send_pli = getattr(receiver, "_send_rtcp_pli", None)
    if send_pli is None:
        return

    media_ssrc = _get_receiver_media_ssrc(receiver)
    if media_ssrc is None:
        logger.debug(
            "[WebRTC] Session %s skipping PLI request: media SSRC unavailable",
            session_id,
        )
        return

    try:
        await send_pli(media_ssrc)
    except Exception:
        logger.warning(
            "[WebRTC] Session %s failed sending PLI for SSRC %s",
            session_id,
            media_ssrc,
            exc_info=True,
        )


async def consume_video_track(
    session: WhipPeerSession,
    track,
    delete_session: Callable[[str], Awaitable[bool]] | None = None,
    *,
    receiver=None,
) -> None:
    logger.info(
        "[WebRTC] Session %s ingesting compressed H.264 track", session.session_id
    )
    watchdog_state = _KeyframeWatchdogState()
    watchdog_task = asyncio.create_task(_watch_keyframe_health(session, watchdog_state))
    media_stream_error = None
    try:
        from aiortc.mediastreams import MediaStreamError as _MediaStreamError

        media_stream_error = _MediaStreamError
    except ModuleNotFoundError:

        class _FallbackMediaStreamError(Exception):
            pass

        media_stream_error = _FallbackMediaStreamError

    try:
        while True:
            try:
                jitter_frame = await track.recv()
            except media_stream_error:
                logger.info("[WebRTC] Session %s track ended", session.session_id)
                break

            captured_at = time.monotonic()
            is_keyframe = annexb_contains_decodable_keyframe(jitter_frame.data)
            if session.media_buffer is not None:
                try:
                    session.media_buffer.append(
                        jitter_frame.data,
                        captured_at=captured_at,
                        is_keyframe=is_keyframe,
                    )
                except Exception:
                    logger.warning(
                        "[WebRTC] Session %s failed ingesting compressed frame",
                        session.session_id,
                        exc_info=True,
                    )
                    continue

            session.last_frame_at = captured_at
            if watchdog_state.last_keyframe_at is None or is_keyframe:
                watchdog_state.last_keyframe_at = captured_at
            if is_keyframe:
                watchdog_state.degraded = False
    finally:
        watchdog_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watchdog_task

        session.mark_closed()

        if get_whip_session(session.session_id) is not None:
            if delete_session is None:
                from cortex.stream.whip.lifecycle import delete_whip_session

                delete_session = lambda sid: delete_whip_session(  # noqa: E731
                    sid,
                    stream_manager=session.stream_manager,
                )
            await delete_session(session.session_id)


__all__ = ["consume_video_track"]
