from __future__ import annotations

"""Legacy note:

WHIP/WebRTC was the earlier public ingest path. Trio now uses camera-scoped
HTTP MPEG-TS ingest for the active public upload interface because it works
with simple outbound HTTP transport and NAT-friendly edge deployment.

This module is retained only as legacy reference code and is not part of the active public ingest path.
"""

import asyncio
import contextlib
import importlib
import logging
import uuid
from datetime import datetime, timezone

from cortex.stream.config import StreamSettings
from cortex.stream.exceptions import (
    MaxSessionsReached,
    SessionNotFound,
    WHIPNegotiationError,
)
from cortex.stream.manager import StreamManager
from cortex.stream.metrics import record_stream_error
from cortex.stream.types import ProviderType, SessionState
from cortex.stream.whip.aiortc_patch import apply_decoder_bypass, restore_decoder
from cortex.stream.whip.ingest import consume_video_track
from cortex.stream.whip.sdp import (
    _add_preferred_transceivers,
    _build_rtc_configuration,
    _offer_direction_is_valid,
    _offer_supports_h264,
    _wait_for_ice_gathering_complete,
)
from cortex.stream.whip.session import WhipPeerSession, _WEBRTC_SCHEME, _whip_sessions

logger = logging.getLogger(__name__)

_ORPHAN_REAPER_INTERVAL_SECONDS = 5.0
_PC_CLOSE_TIMEOUT_SECONDS = 5.0
_session_lock = asyncio.Lock()
_orphan_reaper_task: asyncio.Task[None] | None = None
_teardown_tasks: dict[str, asyncio.Task[bool]] = {}


def _import_aiortc():
    try:
        return importlib.import_module("aiortc")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "aiortc is required for WHIP support; install dependencies from requirements.txt"
        ) from exc


def _get_receiver_for_track(pc, track):
    for transceiver in pc.getTransceivers():
        receiver = transceiver.receiver
        if receiver.track is track:
            return receiver
    return None


def _mark_session_active(stream_manager: StreamManager, session_id: str) -> None:
    try:
        stream_session = stream_manager.get_session(session_id)
    except SessionNotFound:
        return

    if stream_session.state == SessionState.CONNECTING:
        stream_session.transition_to(SessionState.ACTIVE)


async def create_whip_session(
    sdp_offer: str,
    stream_manager: StreamManager,
    settings: StreamSettings,
) -> tuple[str, str]:
    if not _offer_supports_h264(sdp_offer):
        raise WHIPNegotiationError("WHIP offer must include H.264 video")

    if not _offer_direction_is_valid(sdp_offer):
        raise WHIPNegotiationError(
            "WHIP offer must not use recvonly or inactive direction (RFC 9725 section 4.2)"
        )

    aiortc = _import_aiortc()

    async with _session_lock:
        if len(_whip_sessions) >= settings.webrtc_max_sessions:
            raise MaxSessionsReached(
                f"Maximum WebRTC sessions reached ({settings.webrtc_max_sessions})"
            )

        apply_decoder_bypass()

        session_id = str(uuid.uuid4())
        pc = aiortc.RTCPeerConnection(configuration=_build_rtc_configuration())
        _add_preferred_transceivers(pc, sdp_offer)
        stream_session = stream_manager.create_session(
            f"{_WEBRTC_SCHEME}{session_id}",
            ProviderType.WEBRTC,
            session_id=session_id,
        )
        stream_session.transition_to(SessionState.CONNECTING)

        session = WhipPeerSession(
            session_id=session_id,
            pc=pc,
            created_at=datetime.now(timezone.utc),
            loop=asyncio.get_running_loop(),
            media_buffer=stream_session.media_buffer,
            stream_manager=stream_manager,
        )

        @pc.on("connectionstatechange")
        async def on_connectionstatechange() -> None:
            if pc.connectionState in {"failed", "closed"}:
                await delete_whip_session(session_id, stream_manager)

        @pc.on("track")
        def on_track(track) -> None:
            if track.kind != "video":
                logger.info(
                    "[WebRTC] Ignoring non-video track kind=%s for session %s",
                    track.kind,
                    session_id,
                )
                return

            if session.video_task is not None and not session.video_task.done():
                logger.warning(
                    "[WebRTC] Session %s already has an active video track", session_id
                )
                return

            receiver = _get_receiver_for_track(pc, track)
            session.receiver = receiver
            _mark_session_active(stream_manager, session_id)
            session.video_task = asyncio.create_task(
                consume_video_track(
                    session,
                    track,
                    lambda sid: delete_whip_session(sid, stream_manager),
                    receiver=receiver,
                )
            )
            session.video_task.add_done_callback(
                lambda task: _log_video_task_failure(task, session_id)
            )

            @track.on("ended")
            async def on_ended() -> None:
                await delete_whip_session(session_id, stream_manager)

        try:
            await pc.setRemoteDescription(
                aiortc.RTCSessionDescription(sdp=sdp_offer, type="offer")
            )
            answer = await pc.createAnswer()
            await pc.setLocalDescription(answer)
            await _wait_for_ice_gathering_complete(pc)
        except Exception:
            with contextlib.suppress(SessionNotFound):
                stream_manager.close_session(session_id)
            await pc.close()
            raise

        assert pc.localDescription is not None
        _whip_sessions[session_id] = session
        answer_sdp = pc.localDescription.sdp

    logger.info("[WebRTC] Created WHIP session %s", session_id)
    return session_id, answer_sdp


def _log_video_task_failure(task: asyncio.Task[None], session_id: str) -> None:
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.exception(
            "[WebRTC] Session %s video ingest task failed", session_id, exc_info=exc
        )


async def _teardown_whip_session(
    session_id: str,
    session: WhipPeerSession,
    stream_manager: StreamManager | None,
) -> bool:
    logger.info("[WebRTC] Deleting WHIP session %s", session_id)

    current_task = asyncio.current_task()
    if (
        session.video_task is not None
        and session.video_task is not current_task
        and not session.video_task.done()
    ):
        session.video_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await session.video_task

    try:
        await asyncio.wait_for(session.pc.close(), timeout=_PC_CLOSE_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        logger.warning(
            "[WebRTC] Timed out closing peer connection for session %s after %.1fs",
            session_id,
            _PC_CLOSE_TIMEOUT_SECONDS,
        )

    if stream_manager is not None:
        with contextlib.suppress(SessionNotFound):
            stream_manager.close_session(session_id)

    return True


async def delete_whip_session(
    session_id: str,
    stream_manager: StreamManager | None,
) -> bool:
    async with _session_lock:
        teardown_task = _teardown_tasks.get(session_id)
        if teardown_task is None:
            session = _whip_sessions.pop(session_id, None)
            if session is None:
                return False
            session.mark_closed()
            teardown_task = asyncio.create_task(
                _teardown_whip_session(session_id, session, stream_manager)
            )
            _teardown_tasks[session_id] = teardown_task

    try:
        return await asyncio.shield(teardown_task)
    finally:
        if teardown_task.done():
            async with _session_lock:
                if _teardown_tasks.get(session_id) is teardown_task:
                    _teardown_tasks.pop(session_id, None)


async def start_orphan_reaper(
    stream_manager: StreamManager, settings: StreamSettings
) -> None:
    global _orphan_reaper_task

    if _orphan_reaper_task is not None and not _orphan_reaper_task.done():
        return

    async def _run() -> None:
        while True:
            try:
                await asyncio.sleep(_ORPHAN_REAPER_INTERVAL_SECONDS)
                now = datetime.now(timezone.utc)
                grace = settings.stream_orphan_grace_seconds

                stale_session_ids: list[str] = []
                for session_id, session in list(_whip_sessions.items()):
                    try:
                        stream_session = stream_manager.get_session(session_id)
                    except SessionNotFound:
                        stale_session_ids.append(session_id)
                        continue

                    if stream_session.analysis_job_ids:
                        continue
                    if (
                        stream_session.media_buffer is not None
                        and stream_session.media_buffer.consumer_count > 0
                    ):
                        continue
                    if session.pc.connectionState == "connected":
                        continue
                    if (now - session.created_at).total_seconds() <= grace:
                        continue
                    stale_session_ids.append(session_id)

                for session_id in stale_session_ids:
                    logger.info(
                        "[WebRTC] Reaping orphaned WHIP session %s after %ss grace",
                        session_id,
                        grace,
                    )
                    record_stream_error(ProviderType.WEBRTC, "orphan_reaped")
                    try:
                        await delete_whip_session(session_id, stream_manager)
                    except Exception:
                        logger.exception(
                            "[WebRTC] Failed to reap orphaned WHIP session %s",
                            session_id,
                        )
            except asyncio.CancelledError:
                raise
            except Exception:
                record_stream_error(ProviderType.WEBRTC, "orphan_reaper_failure")
                logger.exception("[WebRTC] Orphan reaper failed")

    _orphan_reaper_task = asyncio.create_task(_run())


async def shutdown_all_sessions(stream_manager: StreamManager | None) -> None:
    global _orphan_reaper_task

    if _orphan_reaper_task is not None:
        _orphan_reaper_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await _orphan_reaper_task
        _orphan_reaper_task = None

    for session_id in list(_whip_sessions):
        await delete_whip_session(session_id, stream_manager)


async def reset_webrtc_state(stream_manager: StreamManager | None = None) -> None:
    await shutdown_all_sessions(stream_manager)
    restore_decoder()


__all__ = [
    "create_whip_session",
    "delete_whip_session",
    "reset_webrtc_state",
    "shutdown_all_sessions",
    "start_orphan_reaper",
    "_orphan_reaper_task",
    "_session_lock",
]
