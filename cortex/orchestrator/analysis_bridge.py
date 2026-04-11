from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass

logger = logging.getLogger("cortex.orchestrator.analysis_bridge")

from cortex.orchestrator.camera_registry import get_registry
from cortex.stream.media.shared import SharedBuffer
from cortex.stream.session import StreamSession
from cortex.stream.types import SessionState


@dataclass(slots=True)
class _OwnerAnalysisSession:
    camera_id: str
    shared_buffer: SharedBuffer | None = None

    @property
    def session_id(self) -> str:
        return self.camera_id

    @property
    def state(self) -> SessionState:
        owner = get_registry().get_owner(self.camera_id)
        if owner is None or not owner.subscribers:
            return SessionState.CLOSED
        return SessionState.ACTIVE


async def run_stream_session(
    pipeline,
    session: _OwnerAnalysisSession,
    bridge: AnalysisBridge | None = None,
    bridge_session_id: str | None = None,
) -> None:
    """Run analysis pipeline on frames from a stream session until it closes."""
    import logging

    import cv2

    from cortex.stream.exceptions import FrameCaptureError

    logger = logging.getLogger("cortex.orchestrator.analysis_bridge")

    consecutive_failures = 0
    max_consecutive_failures = 5

    shared: SharedBuffer | None = session.shared_buffer
    if shared is None:
        logger.warning(
            "Session %s has no shared buffer, skipping analysis",
            session.session_id,
        )
        return

    try:
        while session.state == SessionState.ACTIVE:
            # Re-read buffer to avoid stale reference (Bug 11)
            if bridge is not None and bridge_session_id is not None:
                current_shared = bridge._session_buffers.get(bridge_session_id)
                if current_shared is not None and isinstance(
                    current_shared, SharedBuffer
                ):
                    shared = current_shared
                elif shared is None:
                    break

            try:
                result = await shared.get_frame(timeout_seconds=10.0)
            except FrameCaptureError as exc:
                consecutive_failures += 1
                logger.warning(
                    "Frame capture failed (%d/%d): %s",
                    consecutive_failures,
                    max_consecutive_failures,
                    exc,
                )
                if consecutive_failures >= max_consecutive_failures:
                    logger.error(
                        "Too many consecutive frame capture failures, stopping analysis"
                    )
                    break
                await asyncio.sleep(1.0)
                continue

            if result is None:
                await asyncio.sleep(0.5)
                continue

            consecutive_failures = 0
            frame_bgr, _timestamp = result

            if pipeline is not None:
                _, jpeg_buf = cv2.imencode(
                    ".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85]
                )
                await pipeline.process_frame(frame_bgr, jpeg_buf.tobytes())
    finally:
        logger.info("Analysis bridge: session %s ended", session.session_id)


class AnalysisBridge:
    """Connects stream sessions to the Cortex analysis pipeline."""

    def __init__(self):
        self._tasks: dict[str, asyncio.Task] = {}
        self._session_camera_ids: dict[str, str] = {}
        self._session_buffers: dict[str, SharedBuffer | None] = {}
        self._completion_callbacks: dict[str, Callable[[str], None]] = {}

    # ------------------------------------------------------------------
    # Public accessors for cross-module consumers
    # ------------------------------------------------------------------

    def register_session(
        self,
        session_id: str,
        camera_id: str,
        buffer: SharedBuffer | None,
    ) -> None:
        """Register a session's buffer and camera mapping (before the task is known)."""
        self._session_buffers[session_id] = buffer
        self._session_camera_ids[session_id] = camera_id

    def register_session_task(self, session_id: str, task: asyncio.Task) -> None:
        """Store the asyncio task backing a session."""
        self._tasks[session_id] = task

    def get_session_buffer(self, session_id: str) -> SharedBuffer | None:
        """Return the shared buffer for *session_id*, or ``None``."""
        return self._session_buffers.get(session_id)

    def get_camera_id_for_session(self, session_id: str) -> str | None:
        """Return the camera id mapped to *session_id*, or ``None``."""
        return self._session_camera_ids.get(session_id)

    def has_session_camera(self, session_id: str) -> bool:
        """Return ``True`` if *session_id* has a camera mapping."""
        return session_id in self._session_camera_ids

    def handle_owner_task_done(self, camera_id: str, task: asyncio.Task) -> None:
        """Public entry-point for the owner-task completion callback."""
        self._handle_owner_task_done(camera_id, task)

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    async def attach(
        self,
        session: StreamSession,
        camera_id: str | None = None,
        on_complete: Callable[[str], None] | None = None,
    ) -> str:
        pipeline_id = camera_id or session.session_id
        if self._session_camera_ids.get(
            session.session_id
        ) == pipeline_id and self.is_attached(session.session_id):
            if on_complete is not None:
                self._completion_callbacks[session.session_id] = on_complete
            return session.session_id

        session_state = getattr(session, "state", SessionState.ACTIVE)
        if session_state not in (SessionState.CONNECTING, SessionState.ACTIVE):
            if on_complete is not None:
                on_complete(session.session_id)
            return session.session_id

        registry = get_registry()
        existing_owner = registry.get_owner(pipeline_id)
        owner = registry.acquire(
            camera_id=pipeline_id,
            source_url=getattr(session, "source_url", pipeline_id),
            pipeline=None,
            media_buffer=(
                existing_owner.runtime.media_buffer
                if existing_owner is not None
                else getattr(session, "media_buffer", None)
            ),
        )
        registry.add_subscriber(pipeline_id, session.session_id)
        buffer = owner.runtime.media_buffer
        if buffer is not None:
            shared = SharedBuffer(buffer, owner_id=session.session_id)
            shared.__enter__()
            self._session_buffers[session.session_id] = shared
        else:
            shared = None
            self._session_buffers[session.session_id] = None

        try:
            self._session_camera_ids[session.session_id] = pipeline_id
            if on_complete is not None:
                self._completion_callbacks[session.session_id] = on_complete
            else:
                self._completion_callbacks.pop(session.session_id, None)

            task = owner.runtime.analysis_task
            if task is None or task.done():

                async def _init_and_run() -> None:
                    pipeline = owner.runtime.pipeline
                    if pipeline is None:
                        pipeline = await asyncio.to_thread(
                            registry.ensure_pipeline, pipeline_id
                        )
                    analysis_session = _OwnerAnalysisSession(
                        camera_id=pipeline_id,
                        shared_buffer=self._session_buffers.get(session.session_id),
                    )
                    await run_stream_session(
                        pipeline,
                        analysis_session,
                        bridge=self,
                        bridge_session_id=session.session_id,
                    )

                task = asyncio.create_task(_init_and_run())
                owner.runtime.analysis_task = task
                task.add_done_callback(
                    lambda completed_task: self._handle_owner_task_done(
                        pipeline_id,
                        completed_task,
                    )
                )
            self._tasks[session.session_id] = task
        except Exception:
            if isinstance(shared, SharedBuffer):
                shared.__exit__(None, None, None)
                self._session_buffers.pop(session.session_id, None)
            raise
        await asyncio.sleep(0)
        return session.session_id

    def _handle_owner_task_done(self, camera_id: str, task: asyncio.Task) -> None:
        try:
            task.exception()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning("Owner task cleanup failed: %s", exc)

        registry = get_registry()
        owner = registry.get_owner(camera_id)
        if owner is not None and owner.runtime.analysis_task is task:
            owner.runtime.analysis_task = None

        session_ids = [
            session_id
            for session_id, mapped_camera_id in self._session_camera_ids.items()
            if mapped_camera_id == camera_id
        ]
        for session_id in session_ids:
            self._tasks.pop(session_id, None)
            self._session_camera_ids.pop(session_id, None)
            shared = self._session_buffers.pop(session_id, None)
            if isinstance(shared, SharedBuffer):
                shared.__exit__(None, None, None)
            elif shared is not None:
                shared.detach(session_id)
            registry.remove_subscriber(camera_id, session_id)
            on_complete = self._completion_callbacks.pop(session_id, None)
            if on_complete is not None:
                on_complete(session_id)

    async def detach(self, session_id: str) -> None:
        self._tasks.pop(session_id, None)
        camera_id = self._session_camera_ids.pop(session_id, None)
        shared = self._session_buffers.pop(session_id, None)
        self._completion_callbacks.pop(session_id, None)

        if isinstance(shared, SharedBuffer):
            shared.__exit__(None, None, None)
        elif shared is not None:
            shared.detach(session_id)
        if camera_id is not None:
            get_registry().remove_subscriber(camera_id, session_id)

    def is_attached(self, session_id: str) -> bool:
        task = self._tasks.get(session_id)
        return (
            task is not None
            and not task.done()
            and session_id in self._session_camera_ids
        )
