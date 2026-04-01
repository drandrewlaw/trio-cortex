from __future__ import annotations

import asyncio
from collections.abc import Callable

from cortex.stream.session import StreamSession
from cortex.stream.types import SessionState


async def run_stream_session(pipeline, session: StreamSession) -> None:
    """Run a pipeline on frames from a stream session until session closes."""
    import logging
    logger = logging.getLogger("trio.bridge")
    logger.info("Analysis bridge: running pipeline for session %s", session.session_id)
    # TODO: integrate with StreamSession frame delivery
    # For now this is a placeholder — the actual frame loop depends on
    # how the provider delivers frames to the session
    while getattr(session, "state", None) == SessionState.ACTIVE:
        await asyncio.sleep(1)
    logger.info("Analysis bridge: session %s ended", session.session_id)


class AnalysisBridge:
    """Connects stream sessions to the Cortex analysis pipeline."""

    def __init__(self):
        self._tasks: dict[str, asyncio.Task] = {}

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
        task = asyncio.create_task(run_stream_session(None, session))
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
