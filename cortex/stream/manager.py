from __future__ import annotations

import asyncio
import concurrent.futures
from datetime import datetime, timezone
import logging
import threading
from uuid import uuid4

from cortex.db import TrioDB
from cortex.stream.config import StreamSettings
from cortex.stream.exceptions import MaxSessionsReached, SessionNotFound
from cortex.stream.media.source import MediaBuffer
from cortex.stream.metrics import (
    clear_buffer_bytes,
    record_session_closed,
    record_session_created,
)
from cortex.stream.session import StreamSession
from cortex.stream.types import ProviderType, SessionState

logger = logging.getLogger(__name__)


class StreamManager:
    """Thread-safe registry of active stream sessions."""

    def __init__(
        self,
        settings: StreamSettings | None = None,
        db: TrioDB | None = None,
    ) -> None:
        self._settings = settings or StreamSettings()
        self._db = db
        self._sessions: dict[str, StreamSession] = {}
        self._camera_id_index: dict[str, list[str]] = {}
        self._lock = threading.Lock()
        self._runtime_loop: asyncio.AbstractEventLoop | None = None
        self._pending_db_tasks: set[asyncio.Future | concurrent.futures.Future] = set()

    def bind_runtime_loop(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self._runtime_loop = loop or asyncio.get_running_loop()

    def _update_camera_id_index(
        self, session_id: str, old_camera_id: str | None, new_camera_id: str | None
    ) -> None:
        """Update camera_id index when session metadata changes."""
        if old_camera_id:
            sessions = self._camera_id_index.get(old_camera_id)
            if sessions:
                sessions[:] = [s for s in sessions if s != session_id]
                if not sessions:
                    self._camera_id_index.pop(old_camera_id, None)

        if new_camera_id:
            if new_camera_id not in self._camera_id_index:
                self._camera_id_index[new_camera_id] = []
            if session_id not in self._camera_id_index[new_camera_id]:
                self._camera_id_index[new_camera_id].append(session_id)

    def set_session_camera_id(self, session_id: str, camera_id: str | None) -> None:
        """Register or update camera_id for a session.

        Called by orchestrator when setting session.metadata["camera_id"].
        Updates the camera_id index for efficient lookups.
        """
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return

            old_camera_id = session.metadata.get("camera_id")
            if old_camera_id == camera_id:
                return

            session.metadata["camera_id"] = camera_id
            self._update_camera_id_index(session_id, old_camera_id, camera_id)

    def find_sessions_by_camera(self, camera_id: str) -> list[StreamSession]:
        with self._lock:
            self._prune_closed_sessions_locked()
            session_ids = self._camera_id_index.get(camera_id, [])
            sessions = []
            for session_id in session_ids:
                session = self._sessions.get(session_id)
                if session and session.state != SessionState.CLOSED:
                    sessions.append(session)
            return sessions

    def _track_persistence_future(
        self,
        future: asyncio.Future | concurrent.futures.Future,
    ) -> None:
        self._pending_db_tasks.add(future)
        future.add_done_callback(self._pending_db_tasks.discard)

    def _schedule_db_write(self, operation_factory, sync_fallback) -> None:
        if self._db is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None:
            self.bind_runtime_loop(loop)
            task = loop.create_task(operation_factory())
            self._track_persistence_future(task)
            return

        if self._runtime_loop is not None and self._runtime_loop.is_running():
            future = asyncio.run_coroutine_threadsafe(
                operation_factory(),
                self._runtime_loop,
            )
            self._track_persistence_future(future)
        else:
            sync_fallback()

    async def flush_persistence(self) -> None:
        while self._pending_db_tasks:
            pending = tuple(self._pending_db_tasks)
            awaitables = []
            for future in pending:
                if isinstance(future, asyncio.Future):
                    awaitables.append(future)
                else:
                    awaitables.append(asyncio.wrap_future(future))
            results = await asyncio.gather(*awaitables, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    logger.error(
                        "Failed to persist stream session state",
                        exc_info=(type(result), result, result.__traceback__),
                    )

    def persist_session(self, session: StreamSession) -> None:
        if self._db is None:
            return
        self._schedule_db_write(
            lambda: self._db.save_stream_session(session),
            lambda: self._db._save_stream_session_sync(session),
        )

    def _persist_session_state(self, session: StreamSession) -> None:
        if self._db is None:
            return
        self._schedule_db_write(
            lambda: self._db.update_stream_session_state(
                session.session_id,
                session.state.value,
                error=session.error,
                closed_at=session.closed_at,
            ),
            lambda: self._db._update_stream_session_state_sync(
                session.session_id,
                session.state.value,
                error=session.error,
                closed_at=session.closed_at,
            ),
        )

    async def cleanup_stale_sessions_on_startup(self) -> list[str]:
        if self._db is None:
            return []

        closed_session_ids: list[str] = []
        now = datetime.now(timezone.utc)
        for record in await self._db.get_active_stream_sessions():
            error = (
                "Server restarted, WebRTC session not resumable"
                if record["provider_type"] == ProviderType.WEBRTC.value
                else "Server restarted"
            )
            await self._db.update_stream_session_state(
                record["session_id"],
                SessionState.CLOSED.value,
                error=error,
                closed_at=now,
            )
            closed_session_ids.append(record["session_id"])
        return closed_session_ids

    def create_session(
        self,
        source_url: str,
        provider_type: ProviderType,
        *,
        session_id: str | None = None,
        media_buffer: MediaBuffer | None = None,
    ) -> StreamSession:
        with self._lock:
            self._prune_closed_sessions_locked()
            active_count = sum(
                1
                for existing_session in self._sessions.values()
                if existing_session.state != SessionState.CLOSED
            )
            if active_count >= self._settings.stream_max_sessions:
                raise MaxSessionsReached("Maximum stream session limit reached")

            actual_session_id = session_id or uuid4().hex
            if media_buffer is not None:
                buf = media_buffer
                if buf._provider_type is None:
                    buf._provider_type = provider_type.value
                if buf._session_id is None:
                    buf._session_id = actual_session_id
            else:
                buf = MediaBuffer(
                    max_seconds=self._settings.stream_buffer_max_seconds,
                    max_bytes=self._settings.stream_buffer_max_bytes,
                    frame_width=self._settings.stream_analysis_width,
                    frame_height=self._settings.stream_analysis_height,
                    session_id=actual_session_id,
                    provider_type=provider_type.value,
                    input_format="h264"
                    if provider_type == ProviderType.WEBRTC
                    else "mpegts",
                )
            session = StreamSession(
                session_id=actual_session_id,
                provider_type=provider_type,
                source_url=source_url,
                state=SessionState.CREATED,
                created_at=datetime.now(timezone.utc),
                media_buffer=buf,
                on_persist=self._persist_session_state,
            )
            self._sessions[session.session_id] = session
            record_session_created(session.provider_type)
            self.persist_session(session)
            return session

    def get_session(self, session_id: str) -> StreamSession:
        with self._lock:
            self._prune_closed_sessions_locked()
            session = self._sessions.get(session_id)
            if session is None:
                raise SessionNotFound(f"Unknown stream session: {session_id}")
            return session

    def close_session(self, session_id: str) -> None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise SessionNotFound(f"Unknown stream session: {session_id}")

            if session.state == SessionState.CLOSED:
                return

            if session.state == SessionState.ACTIVE:
                session.transition_to(SessionState.DRAINING)
                session.transition_to(SessionState.CLOSED)
            elif session.state == SessionState.DRAINING:
                session.transition_to(SessionState.CLOSED)
            elif session.state == SessionState.FAILED:
                session.transition_to(SessionState.CLOSED)
            elif session.state != SessionState.CLOSED:
                session.transition_to(SessionState.CLOSED)

            duration = (session.closed_at - session.created_at).total_seconds()
            clear_buffer_bytes(session.session_id)
            record_session_closed(session.provider_type, duration)
            session.provider_handle = None
            session.analysis_job_ids.clear()

    def list_sessions(self) -> list[StreamSession]:
        with self._lock:
            self._prune_closed_sessions_locked()
            return list(self._sessions.values())

    def session_count(self) -> int:
        with self._lock:
            self._prune_closed_sessions_locked()
            return sum(
                1
                for session in self._sessions.values()
                if session.state != SessionState.CLOSED
            )

    def _prune_closed_sessions_locked(self) -> None:
        ttl = self._settings.stream_closed_session_ttl_seconds
        if ttl <= 0:
            pruned_sessions = {
                session_id: session
                for session_id, session in self._sessions.items()
                if session.state != SessionState.CLOSED
            }
            pruned_ids = set(self._sessions.keys()) - set(pruned_sessions.keys())
            self._sessions = pruned_sessions
            self._cleanup_camera_id_index(pruned_ids)
            return

        now = datetime.now(timezone.utc)
        stale_session_ids = [
            session_id
            for session_id, session in self._sessions.items()
            if session.state == SessionState.CLOSED
            and session.closed_at is not None
            and (now - session.closed_at).total_seconds() >= ttl
        ]
        for session_id in stale_session_ids:
            del self._sessions[session_id]
        self._cleanup_camera_id_index(stale_session_ids)

    def _cleanup_camera_id_index(self, session_ids: set[str]) -> None:
        for session_id in session_ids:
            for camera_id, session_list in list(self._camera_id_index.items()):
                session_list[:] = [s for s in session_list if s != session_id]
                if not session_list:
                    self._camera_id_index.pop(camera_id, None)
