"""HTTP MPEG-TS ingest handler.

Handles camera-scoped HTTP MPEG-TS byte-sink ingest, including idle
reaper timers and analysis attachment — concerns that are completely
separate from the session-based ``POST /sessions`` flow.
"""

from __future__ import annotations

import asyncio
import logging
import time

from cortex.orchestrator.analysis_bridge import AnalysisBridge
from cortex.orchestrator.camera_registry import CameraOwnerRecord, get_registry
from cortex.stream.config import StreamSettings
from cortex.stream.manager import StreamManager
from cortex.stream.media.keyframe import mpegts_contains_decodable_keyframe
from cortex.stream.media.shared import SharedBuffer
from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.detector import ProviderDetector

logger = logging.getLogger(__name__)


class HttpIngestHandler:
    """Handles camera-scoped HTTP MPEG-TS byte-sink ingest."""

    def __init__(
        self,
        manager: StreamManager,
        bridge: AnalysisBridge,
        settings: StreamSettings,
    ):
        self._manager = manager
        self._bridge = bridge
        self._settings = settings
        self._idle_tasks: dict[str, asyncio.Task] = {}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_media_buffer(self) -> MediaBuffer:
        return MediaBuffer(
            max_seconds=self._settings.stream_buffer_max_seconds,
            max_bytes=self._settings.stream_buffer_max_bytes,
            frame_width=self._settings.stream_analysis_width,
            frame_height=self._settings.stream_analysis_height,
        )

    def _ensure_owner(self, camera_id: str) -> CameraOwnerRecord:
        """Return the existing owner or create one for http-ingest URLs."""
        registry = get_registry()
        owner = registry.get_owner(camera_id)
        if owner is not None:
            return owner

        source_url = f"http-ingest://{camera_id}"
        owner_source = ProviderDetector.build_owner_spec(source_url)
        owner_media_buffer = self._make_media_buffer()
        return registry.acquire(
            camera_id=camera_id,
            source_url=source_url,
            pipeline=None,
            media_buffer=owner_media_buffer,
            owner_source=owner_source,
            create_ingest_provider=None,
            normalized_source=owner_source.normalized_source,
        )

    # ------------------------------------------------------------------
    # Per-camera idle reaper
    # ------------------------------------------------------------------

    def reset_idle_timer(self, camera_id: str) -> None:
        """Reset (or start) the idle timer for a camera's ingest.

        Each incoming POST resets the timer.  If no POST arrives within
        ``stream_ingest_camera_idle_seconds`` the analysis is detached and
        the owner reaped.
        """
        old_task = self._idle_tasks.get(camera_id)
        if old_task is not None and not old_task.done():
            old_task.cancel()

        timeout = self._settings.stream_ingest_camera_idle_seconds
        task = asyncio.create_task(
            self._idle_reaper(camera_id, timeout),
            name=f"ingest-idle-reaper-{camera_id}",
        )
        self._idle_tasks[camera_id] = task

    async def _idle_reaper(self, camera_id: str, timeout: float) -> None:
        try:
            await asyncio.sleep(timeout)
        except asyncio.CancelledError:
            return
        logger.info(
            "Ingest idle timeout (%.0fs) for camera %s — stopping analysis",
            timeout,
            camera_id,
        )
        self._idle_tasks.pop(camera_id, None)
        registry = get_registry()
        owner = registry.get_owner(camera_id)
        if owner is None:
            return
        await self._cancel_analysis_and_reap(registry, owner, camera_id)

    async def _cancel_analysis_and_reap(
        self, registry, owner: CameraOwnerRecord, camera_id: str
    ) -> None:
        analysis_task = owner.runtime.analysis_task
        if analysis_task is not None and not analysis_task.done():
            analysis_task.cancel()
            try:
                await analysis_task
            except asyncio.CancelledError:
                pass
        registry.reap_owner(camera_id)

    def cancel_idle_timer(self, camera_id: str) -> None:
        """Cancel the idle reaper for a camera (e.g. during shutdown)."""
        task = self._idle_tasks.pop(camera_id, None)
        if task is not None and not task.done():
            task.cancel()

    # ------------------------------------------------------------------
    # Analysis attachment
    # ------------------------------------------------------------------

    async def ensure_analysis(self, camera_id: str) -> None:
        """Attach analysis for an HTTP ingest camera (idempotent).

        Uses a stable ``ingest:{camera_id}`` key so the bridge recognises
        repeat calls and does not re-create the analysis task.
        """
        ingest_session_id = f"ingest:{camera_id}"
        if self._bridge.is_attached(ingest_session_id):
            return

        registry = get_registry()
        owner = registry.get_owner(camera_id)
        if owner is None:
            return

        shared = SharedBuffer(owner.runtime.media_buffer, owner_id=ingest_session_id)
        shared.__enter__()
        self._bridge.register_session(ingest_session_id, camera_id, shared)

        task = owner.runtime.analysis_task
        if task is None or task.done():
            pipeline = owner.runtime.pipeline
            if pipeline is None:
                pipeline = await asyncio.to_thread(registry.ensure_pipeline, camera_id)

            async def _run() -> None:
                from cortex.orchestrator.analysis_bridge import (
                    _OwnerAnalysisSession,
                    run_stream_session,
                )

                analysis_session = _OwnerAnalysisSession(
                    camera_id=camera_id,
                    shared_buffer=self._bridge.get_session_buffer(ingest_session_id),
                )
                await run_stream_session(
                    pipeline,
                    analysis_session,
                    bridge=self._bridge,
                    bridge_session_id=ingest_session_id,
                )

            task = asyncio.create_task(_run(), name=f"ingest-analysis-{camera_id}")
            owner.runtime.analysis_task = task
            task.add_done_callback(
                lambda completed_task: self._bridge.handle_owner_task_done(
                    camera_id,
                    completed_task,
                )
            )

        self._bridge.register_session_task(ingest_session_id, task)
        registry.add_subscriber(camera_id, ingest_session_id)

    # ------------------------------------------------------------------
    # Main ingest entry point
    # ------------------------------------------------------------------

    async def ingest(self, camera_id: str, request) -> None:
        self._ensure_owner(camera_id)

        registry = get_registry()
        owner = registry.get_owner(camera_id)
        media_buffer = owner.runtime.media_buffer

        await self.ensure_analysis(camera_id)
        self.reset_idle_timer(camera_id)

        stream = request.stream().__aiter__()
        while True:
            try:
                chunk = await self._read_next_chunk(
                    stream, self._settings.stream_ingest_idle_timeout_seconds
                )
            except StopAsyncIteration:
                return
            except TimeoutError:
                return

            if not chunk:
                continue

            media_buffer.append(
                chunk,
                captured_at=time.monotonic(),
                is_keyframe=mpegts_contains_decodable_keyframe(chunk),
            )

    async def _read_next_chunk(self, stream, timeout_seconds: float):
        async with asyncio.timeout(timeout_seconds):
            return await anext(stream)
