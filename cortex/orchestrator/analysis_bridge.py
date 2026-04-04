from __future__ import annotations

import asyncio
from collections.abc import Callable

try:
    from pipeline_unified import UnifiedPipeline
except Exception:  # pragma: no cover - optional dependency at import time
    UnifiedPipeline = None

from cortex.stream.session import StreamSession
from cortex.stream.types import SessionState


async def run_stream_session(pipeline, session: StreamSession) -> None:
    """Run analysis pipeline on frames from a stream session until it closes."""
    import logging

    import cv2

    from cortex.stream.exceptions import FrameCaptureError

    logger = logging.getLogger("trio.pipeline")

    buffer = session.media_buffer
    if buffer is None:
        logger.warning(
            "Session %s has no media buffer, skipping analysis", session.session_id
        )
        return

    consecutive_failures = 0
    max_consecutive_failures = 5

    try:
        while getattr(session, "state", None) == SessionState.ACTIVE:
            try:
                result = await buffer.get_frame(timeout_seconds=10.0)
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
        if pipeline is not None and hasattr(pipeline, "finish"):
            pipeline.finish()
        logger.info("Analysis bridge: session %s ended", session.session_id)


class AnalysisBridge:
    """Connects stream sessions to the Cortex analysis pipeline."""

    def __init__(self):
        self._tasks: dict[str, asyncio.Task] = {}

    @staticmethod
    def _create_pipeline(camera_id: str):
        """Create and initialize a UnifiedPipeline for analysis."""
        import logging

        logger = logging.getLogger("trio.bridge")
        try:
            if UnifiedPipeline is None:
                raise RuntimeError("UnifiedPipeline unavailable")
            pipeline = UnifiedPipeline(camera_id, camera_id)
            pipeline.init_components()
            return pipeline
        except Exception:
            logger.warning(
                "Could not create UnifiedPipeline, running without analysis",
                exc_info=True,
            )
            return None

    async def attach(
        self,
        session: StreamSession,
        camera_id: str | None = None,
        on_complete: Callable[[str], None] | None = None,
    ) -> str:
        pipeline_id = camera_id or session.session_id
        session_state = getattr(session, "state", SessionState.ACTIVE)
        if session_state not in (SessionState.CONNECTING, SessionState.ACTIVE):
            if on_complete is not None:
                on_complete(session.session_id)
            return session.session_id

        async def _init_and_run():
            pipeline = await asyncio.to_thread(self._create_pipeline, pipeline_id)
            await run_stream_session(pipeline, session)

        task = asyncio.create_task(_init_and_run())
        self._tasks[session.session_id] = task
        task.add_done_callback(
            lambda completed_task: self._handle_task_done(
                session.session_id,
                completed_task,
                on_complete,
            )
        )
        await asyncio.sleep(0)
        return session.session_id

    def _handle_task_done(
        self,
        session_id: str,
        task: asyncio.Task,
        on_complete: Callable[[str], None] | None,
    ) -> None:
        if self._tasks.get(session_id) is task:
            self._tasks.pop(session_id, None)
        if on_complete is not None:
            on_complete(session_id)

    async def detach(self, session_id: str) -> None:
        task = self._tasks.pop(session_id, None)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    def is_attached(self, session_id: str) -> bool:
        task = self._tasks.get(session_id)
        return task is not None and not task.done()
