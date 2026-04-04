from __future__ import annotations

import asyncio
import logging

from cortex.orchestrator.analysis_bridge import AnalysisBridge
from cortex.stream.config import StreamSettings
from cortex.stream.exceptions import (
    CameraIngestConflict,
    SessionNotFound,
    StreamError,
    StreamResolutionError,
)
from cortex.stream.manager import StreamManager
from cortex.stream.providers.http_mpegts_ingest import HttpMpegtsIngestProvider
from cortex.stream.providers.rtsp import RTSPProvider
from cortex.stream.providers.youtube import YouTubeProvider
from cortex.stream.types import ProviderType, SessionState
from cortex.stream.whip import (
    apply_decoder_bypass,
    create_whip_session as create_whip_peer_session,
    delete_whip_session,
    shutdown_all_sessions,
    start_orphan_reaper,
)

logger = logging.getLogger(__name__)


class StreamOrchestrator:
    """Single entry point for stream and analysis workflows."""

    def __init__(
        self,
        stream_manager: StreamManager,
        analysis_bridge: AnalysisBridge,
        settings: StreamSettings,
    ):
        self._manager = stream_manager
        self._bridge = analysis_bridge
        self._settings = settings

    @staticmethod
    def _detect_provider(url: str) -> ProviderType:
        if "youtube.com" in url or "youtu.be" in url:
            return ProviderType.YOUTUBE
        if url.startswith("rtsp://") or url.startswith("rtsps://"):
            return ProviderType.RTSP
        raise StreamResolutionError(f"Cannot detect provider for URL: {url}")

    def list_sessions(self):
        return self._manager.list_sessions()

    def get_session(self, session_id: str):
        return self._manager.get_session(session_id)

    def _find_active_camera_ingest(self, camera_id: str):
        for session in self._manager.list_sessions():
            if session.state == SessionState.CLOSED:
                continue
            if session.metadata.get("camera_id") != camera_id:
                continue
            if session.provider_type != ProviderType.HTTP_MPEGTS:
                continue
            return session
        return None

    async def create_session(
        self,
        source_url: str,
        provider_type: ProviderType | None = None,
        auto_analyze: bool = False,
        camera_id: str | None = None,
    ):
        provider_type = provider_type or self._detect_provider(source_url)
        session = self._manager.create_session(source_url, provider_type)
        provider = None
        try:
            if provider_type == ProviderType.YOUTUBE:
                provider = YouTubeProvider(
                    source_url, session.media_buffer, self._settings
                )
            elif provider_type == ProviderType.RTSP:
                provider = RTSPProvider(
                    source_url, session.media_buffer, self._settings
                )
            else:
                raise StreamError(f"Unsupported provider type: {provider_type.value}")
        except Exception:
            self._manager.close_session(session.session_id)
            raise

        session.provider_handle = provider
        if camera_id is not None:
            session.metadata["camera_id"] = camera_id
        session.metadata["auto_analyze"] = auto_analyze
        self._manager.persist_session(session)

        try:
            session.transition_to(SessionState.CONNECTING)
            await asyncio.wait_for(
                provider.start(),
                timeout=self._settings.stream_provider_start_timeout_seconds,
            )
            if provider.is_connected():
                session.transition_to(SessionState.ACTIVE)
            if auto_analyze:
                await self.attach_analysis(session.session_id, camera_id)
        except asyncio.TimeoutError as exc:
            session.error = "Timed out while starting stream provider"
            session.transition_to(SessionState.FAILED)
            if provider is not None:
                await self._stop_provider_for_failed_session(session, provider)
            self._manager.close_session(session.session_id)
            raise StreamError(session.error) from exc
        except StreamResolutionError:
            session.error = "Failed to resolve stream URL"
            if session.state != SessionState.ACTIVE:
                session.transition_to(SessionState.FAILED)
            if provider is not None:
                await self._stop_provider_for_failed_session(session, provider)
            self._manager.close_session(session.session_id)
            raise
        except Exception as exc:
            session.error = str(exc)
            if session.state != SessionState.ACTIVE:
                session.transition_to(SessionState.FAILED)
            if provider is not None:
                await self._stop_provider_for_failed_session(session, provider)
            self._manager.close_session(session.session_id)
            raise

        return session

    async def _stop_provider_for_failed_session(self, session, provider) -> None:
        try:
            await provider.stop()
        except Exception:
            logger.exception(
                "Failed to stop provider during session cleanup for %s",
                session.session_id,
            )
        finally:
            session.provider_handle = None

    async def create_whip_session(self, sdp_offer: str):
        session_id, sdp_answer = await create_whip_peer_session(
            sdp_offer,
            self._manager,
            self._settings,
        )
        return self._manager.get_session(session_id), sdp_answer

    async def ingest_http_mpegts(self, camera_id: str, request) -> None:
        if self._find_active_camera_ingest(camera_id) is not None:
            raise CameraIngestConflict(
                f"Camera {camera_id} already has an active ingest"
            )

        session = self._manager.create_session(
            f"http-ingest://{camera_id}",
            ProviderType.HTTP_MPEGTS,
        )
        session.metadata["camera_id"] = camera_id
        session.metadata["auto_analyze"] = True
        session.metadata["ingest_transport"] = "http_mpegts"
        logger.info(
            "Created HTTP MPEG-TS ingest session %s for camera %s",
            session.session_id,
            camera_id,
        )

        def activate_session() -> None:
            if session.state == SessionState.CONNECTING:
                session.transition_to(SessionState.ACTIVE)

        provider = HttpMpegtsIngestProvider(
            request,
            session.media_buffer,
            on_first_payload=activate_session,
            idle_timeout_seconds=self._settings.stream_ingest_idle_timeout_seconds,
        )
        session.provider_handle = provider
        self._manager.persist_session(session)

        try:
            session.transition_to(SessionState.CONNECTING)
            await provider.start()
            await self.attach_analysis(session.session_id, camera_id)
            await provider.wait()
        except Exception as exc:
            session.error = str(exc)
            if session.state != SessionState.ACTIVE:
                session.transition_to(SessionState.FAILED)
            logger.warning(
                "HTTP MPEG-TS ingest session %s for camera %s failed: %s",
                session.session_id,
                camera_id,
                session.error,
            )
            raise
        finally:
            await self.detach_analysis(session.session_id)
            if session.provider_handle is not None:
                await session.provider_handle.stop()
            if session.state == SessionState.ACTIVE:
                session.transition_to(SessionState.DRAINING)
            buffered_bytes = 0
            if session.media_buffer is not None:
                buffered_bytes = session.media_buffer.snapshot()[0]
            self._manager.close_session(session.session_id)
            logger.info(
                "Closed HTTP MPEG-TS ingest session %s for camera %s (state=%s buffered_bytes=%d error=%s)",
                session.session_id,
                camera_id,
                session.state.value,
                buffered_bytes,
                session.error or "",
            )

    async def stop_session(self, session_id: str) -> None:
        session = self._manager.get_session(session_id)
        await self.detach_analysis(session_id)
        if session.provider_handle is not None:
            await session.provider_handle.stop()
        elif session.provider_type == ProviderType.WEBRTC:
            await delete_whip_session(session_id, self._manager)
            return
        self._manager.close_session(session_id)

    async def attach_analysis(
        self, session_id: str, camera_id: str | None = None
    ) -> str:
        session = self._manager.get_session(session_id)
        if self._bridge.is_attached(session_id):
            return session_id
        task_id = await self._bridge.attach(
            session,
            camera_id,
            on_complete=self._clear_analysis_job,
        )
        if task_id not in session.analysis_job_ids:
            session.analysis_job_ids.append(task_id)
        if not self._bridge.is_attached(session_id):
            self._clear_analysis_job(task_id)
        return task_id

    async def detach_analysis(self, session_id: str) -> None:
        await self._bridge.detach(session_id)
        try:
            session = self._manager.get_session(session_id)
        except SessionNotFound:
            return
        session.analysis_job_ids = [
            job_id for job_id in session.analysis_job_ids if job_id != session_id
        ]

    def _clear_analysis_job(self, session_id: str) -> None:
        try:
            session = self._manager.get_session(session_id)
        except SessionNotFound:
            return
        session.analysis_job_ids = [
            job_id for job_id in session.analysis_job_ids if job_id != session_id
        ]

    async def startup(self) -> None:
        self._manager.bind_runtime_loop()
        for session_id in await self._manager.cleanup_stale_sessions_on_startup():
            logger.info("Marked stale session %s as closed", session_id)

    async def shutdown(self) -> None:
        session_ids = [session.session_id for session in self._manager.list_sessions()]
        tasks = [
            asyncio.create_task(self.stop_session(session_id))
            for session_id in session_ids
        ]
        if tasks:
            try:
                results = await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=self._settings.stream_shutdown_timeout_seconds,
                )
            except asyncio.TimeoutError:
                for task in tasks:
                    task.cancel()
                results = await asyncio.gather(*tasks, return_exceptions=True)
                logger.warning("Timed out while shutting down stream sessions")
            for result in results:
                if isinstance(result, SessionNotFound):
                    continue
                if isinstance(result, Exception):
                    logger.warning("Stream session shutdown error: %s", result)
        await shutdown_all_sessions(self._manager)
