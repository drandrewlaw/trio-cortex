from __future__ import annotations

import asyncio
import logging

from cortex.orchestrator.analysis_bridge import AnalysisBridge
from cortex.orchestrator.camera_registry import (
    CameraOwnerRecord,
    OwnerSourceSpec,
    get_registry,
)
from cortex.orchestrator.ingest_handler import HttpIngestHandler

from cortex.stream.config import StreamSettings
from cortex.stream.exceptions import (
    MaxStreamsReached,
    SessionNotFound,
    StreamError,
    StreamResolutionError,
)
from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.detector import ProviderDetector
from cortex.stream.providers.earthcam import EarthCamIngestProvider
from cortex.stream.providers.hls_resolver import HLSResolverProvider
from cortex.stream.manager import StreamManager
from cortex.stream.providers.base import StreamProvider
from cortex.stream.providers.proxy import resolve_proxy_config
from cortex.stream.providers.rtsp import RTSPProvider
from cortex.stream.providers.youtube import YouTubeProvider
from cortex.stream.session import StreamSession
from cortex.stream.types import ProviderType, SessionState

logger = logging.getLogger(__name__)
_BOOT_OWNER_PROVIDERS = frozenset({"earthcam", "youtube", "hls", "rtsp"})


class StreamOrchestrator:
    """Single entry point for stream and analysis workflows."""

    def __init__(
        self,
        stream_manager: StreamManager,
        analysis_bridge: AnalysisBridge,
        settings: StreamSettings,
    ) -> None:
        self._manager = stream_manager
        self._bridge = analysis_bridge
        self._settings = settings
        self._ingest_handler = HttpIngestHandler(
            stream_manager, analysis_bridge, settings
        )

    def _make_owner_media_buffer(self) -> MediaBuffer:
        return MediaBuffer(
            max_seconds=self._settings.stream_buffer_max_seconds,
            max_bytes=self._settings.stream_buffer_max_bytes,
            frame_width=self._settings.stream_analysis_width,
            frame_height=self._settings.stream_analysis_height,
        )

    def _create_owner_ingest_provider(
        self,
        owner_source: OwnerSourceSpec,
        media_buffer: MediaBuffer,
    ) -> StreamProvider:
        if owner_source.provider == "youtube":
            return YouTubeProvider(
                owner_source.source_url, media_buffer, self._settings
            )
        if owner_source.provider == "rtsp":
            return RTSPProvider(owner_source.source_url, media_buffer, self._settings)
        if owner_source.provider == "hls":
            return HLSResolverProvider(
                owner_source.source_url,
                media_buffer,
                settings=self._settings,
                proxy_config=resolve_proxy_config(self._settings),
            )
        if owner_source.provider == "earthcam":
            earthcam_key = owner_source.provider_data["earthcam_key"]
            return EarthCamIngestProvider(
                earthcam_key,
                media_buffer,
                settings=self._settings,
            )
        raise StreamError(
            f"Unsupported registry ingest provider: {owner_source.provider}"
        )

    def ensure_camera_owner(
        self,
        camera_id: str,
        source_url: str,
        *,
        media_buffer: MediaBuffer | None = None,
        pipeline=None,
    ) -> CameraOwnerRecord:
        owner_source = ProviderDetector.build_owner_spec(source_url)
        owner_media_buffer = media_buffer or self._make_owner_media_buffer()
        create_ingest_provider = None
        if owner_source.provider in {
            "earthcam",
            "youtube",
            "hls",
            "rtsp",
        }:

            def create_ingest_provider():
                return self._create_owner_ingest_provider(
                    owner_source,
                    owner_media_buffer,
                )

        return get_registry().acquire(
            camera_id=camera_id,
            source_url=source_url,
            pipeline=pipeline,
            media_buffer=owner_media_buffer,
            owner_source=owner_source,
            create_ingest_provider=create_ingest_provider,
            normalized_source=owner_source.normalized_source,
        )

    def create_owner_ingest(self, camera_id: str) -> StreamProvider | None:
        return get_registry().ensure_ingest_provider(camera_id)

    async def autostart_enabled_cameras(self, cameras: list[dict]) -> int:
        """Start autonomous ingest + analysis for every enabled camera at boot.

        Creates a real session per camera via :meth:`create_session` so that
        ffmpeg ingest starts, the shared ``MediaBuffer`` fills, and the
        analysis pipeline (YOLO → V-JEPA → VLM) begins processing frames
        immediately — no client connection required.
        """
        concurrency_limit = max(1, self._settings.stream_autostart_max_concurrency)
        semaphore = asyncio.Semaphore(concurrency_limit)
        candidates: list[tuple[str, str]] = []

        for camera in cameras:
            if not camera.get("enabled", True):
                continue

            camera_id = camera.get("id")
            source_url = camera.get("source_url")
            if not camera_id or not source_url:
                continue

            owner_source = ProviderDetector.build_owner_spec(source_url)
            if owner_source.provider not in _BOOT_OWNER_PROVIDERS:
                logger.warning(
                    "Skipping boot auto-start for %s: unsupported source %s",
                    camera_id,
                    source_url[:50],
                )
                continue

            candidates.append((camera_id, source_url))

        async def _autostart_camera(camera_id: str, source_url: str) -> bool:
            async with semaphore:
                try:
                    provider_type = ProviderDetector.detect(source_url)
                    await self.create_session(
                        source_url,
                        provider_type=provider_type,
                        auto_analyze=True,
                        camera_id=camera_id,
                    )
                    return True
                except Exception:
                    logger.warning(
                        "Auto-start failed for %s (%s), skipping",
                        camera_id,
                        source_url[:50],
                        exc_info=True,
                    )
                    return False

        if not candidates:
            return 0

        results = await asyncio.gather(
            *[
                _autostart_camera(camera_id, source_url)
                for camera_id, source_url in candidates
            ]
        )
        return sum(1 for started in results if started)

    def list_sessions(self) -> list[StreamSession]:
        return self._manager.list_sessions()

    def get_session(self, session_id: str) -> StreamSession:
        return self._manager.get_session(session_id)

    async def create_session(
        self,
        source_url: str,
        provider_type: ProviderType | None = None,
        auto_analyze: bool = False,
        camera_id: str | None = None,
    ) -> StreamSession:
        provider_type = provider_type or ProviderDetector.detect(source_url)
        owner_source = ProviderDetector.build_owner_spec(source_url)
        registry = get_registry()

        existing_owner = registry.find_owner_by_normalized_source(
            owner_source.normalized_source
        )
        if existing_owner is not None:
            effective_camera_id = existing_owner.camera_id
        else:
            effective_camera_id = camera_id or owner_source.normalized_source

        owner = registry.get_owner(effective_camera_id)
        shared_provider = owner.runtime.ingest_provider if owner is not None else None
        shared_buffer = owner.runtime.media_buffer if owner is not None else None

        needs_start = shared_provider is None or not shared_provider.is_connected()

        if (
            needs_start
            and registry.active_stream_count() >= self._settings.stream_max_streams
        ):
            raise MaxStreamsReached("Maximum stream limit reached")

        if owner is not None and not needs_start:
            session = self._manager.create_session(
                source_url, provider_type, media_buffer=shared_buffer
            )
            session.provider_handle = shared_provider
            session.transition_to(SessionState.CONNECTING)
            session.transition_to(SessionState.ACTIVE)
        else:
            return await self._start_provider_and_finalize_session(
                source_url=source_url,
                provider_type=provider_type,
                owner_source=owner_source,
                owner=owner,
                effective_camera_id=effective_camera_id,
                camera_id=camera_id,
                auto_analyze=auto_analyze,
            )

        if camera_id is not None:
            session.metadata["camera_id"] = camera_id
        session.metadata["auto_analyze"] = auto_analyze
        session.metadata["dedup_camera_id"] = effective_camera_id
        self._manager.persist_session(session)

        registry.add_subscriber(effective_camera_id, session.session_id)

        if auto_analyze:
            await self.attach_analysis(
                session.session_id, camera_id or effective_camera_id
            )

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

    async def _start_provider_and_finalize_session(
        self,
        source_url: str,
        provider_type: ProviderType,
        owner_source: OwnerSourceSpec,
        owner: CameraOwnerRecord | None,
        effective_camera_id: str,
        camera_id: str | None,
        auto_analyze: bool,
    ) -> StreamSession:
        if owner is None:
            owner = self.ensure_camera_owner(
                camera_id=effective_camera_id,
                source_url=source_url,
            )

        session = self._manager.create_session(
            source_url,
            provider_type,
            media_buffer=owner.runtime.media_buffer,
        )

        provider = None
        try:
            provider = self._create_owner_ingest_provider(
                owner_source, owner.runtime.media_buffer
            )
            owner.runtime.ingest_provider = provider
            session.provider_handle = provider

            session.transition_to(SessionState.CONNECTING)
            await asyncio.wait_for(
                provider.start(),
                timeout=self._settings.stream_provider_start_timeout_seconds,
            )
            if provider.is_connected():
                session.transition_to(SessionState.ACTIVE)

            if camera_id is not None:
                session.metadata["camera_id"] = camera_id
            session.metadata["auto_analyze"] = auto_analyze
            session.metadata["dedup_camera_id"] = effective_camera_id
            self._manager.persist_session(session)

            get_registry().add_subscriber(effective_camera_id, session.session_id)

            if auto_analyze:
                await self.attach_analysis(
                    session.session_id, camera_id or effective_camera_id
                )

            return session
        except asyncio.TimeoutError as exc:
            session.error = "Timed out while starting stream provider"
            session.transition_to(SessionState.FAILED)
            if provider is not None:
                await self._stop_provider_for_failed_session(session, provider)
            self._manager.close_session(session.session_id)
            get_registry().reap_owner(effective_camera_id)
            raise StreamError(session.error) from exc
        except StreamResolutionError:
            session.error = "Failed to resolve stream URL"
            if session.state != SessionState.ACTIVE:
                session.transition_to(SessionState.FAILED)
            if provider is not None:
                await self._stop_provider_for_failed_session(session, provider)
            self._manager.close_session(session.session_id)
            get_registry().reap_owner(effective_camera_id)
            raise
        except Exception as exc:
            session.error = str(exc)
            if session.state == SessionState.CREATED:
                session.transition_to(SessionState.CLOSED)
            elif session.state != SessionState.ACTIVE:
                session.transition_to(SessionState.FAILED)
            if provider is not None:
                await self._stop_provider_for_failed_session(session, provider)
            self._manager.close_session(session.session_id)
            get_registry().reap_owner(effective_camera_id)
            raise

    async def ingest_http_mpegts(self, camera_id: str, request) -> None:
        await self._ingest_handler.ingest(camera_id, request)

    async def stop_session(self, session_id: str) -> None:
        session = self._manager.get_session(session_id)
        dedup_camera_id = session.metadata.get("dedup_camera_id")

        should_stop_provider, provider_to_stop = self._resolve_stop_provider(
            session_id, dedup_camera_id
        )

        await self.detach_analysis(session_id)

        if dedup_camera_id is not None:
            if should_stop_provider and provider_to_stop is not None:
                await provider_to_stop.stop()
            session.provider_handle = None
        else:
            if session.provider_handle is not None:
                await session.provider_handle.stop()

        self._manager.close_session(session_id)

    def _resolve_stop_provider(
        self, session_id: str, dedup_camera_id: str | None
    ) -> tuple[bool, StreamProvider | None]:
        if dedup_camera_id is None:
            return True, None

        registry = get_registry()
        owner = registry.get_owner(dedup_camera_id)
        if owner is None:
            return True, None

        other_subscribers = [s for s in owner.subscribers if s != session_id]
        if other_subscribers:
            return False, None

        return True, owner.runtime.ingest_provider

    async def attach_analysis(
        self, session_id: str, camera_id: str | None = None
    ) -> str:
        session = self._manager.get_session(session_id)
        source_url = session.source_url

        dedup_camera_id = session.metadata.get("dedup_camera_id")
        effective_camera_id = dedup_camera_id or camera_id or session.session_id

        registry = get_registry()
        existing_owner = registry.get_owner(effective_camera_id)

        if existing_owner is None:
            self.ensure_camera_owner(
                camera_id=effective_camera_id,
                source_url=source_url,
                media_buffer=session.media_buffer,
            )

        registry.add_subscriber(effective_camera_id, session_id)

        if not self._bridge.is_attached(session_id):
            task_id = await self._bridge.attach(
                session,
                effective_camera_id,
                on_complete=self._clear_analysis_job,
            )
            if task_id not in session.analysis_job_ids:
                session.analysis_job_ids.append(task_id)
            if not self._bridge.is_attached(session_id):
                self._clear_analysis_job(task_id)
            return task_id

        return session_id

    async def detach_analysis(self, session_id: str) -> None:
        try:
            session = self._manager.get_session(session_id)
            dedup_camera_id = session.metadata.get("dedup_camera_id")
            camera_id = dedup_camera_id or session.metadata.get("camera_id", session_id)
        except SessionNotFound:
            camera_id = session_id

        registry = get_registry()
        registry.remove_subscriber(camera_id, session_id)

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
        reaped_owners = get_registry().reap_all_owners()
        for camera_id in reaped_owners:
            logger.info("Reaped stale owner on startup for camera_id=%s", camera_id)
        for session_id in await self._manager.cleanup_stale_sessions_on_startup():
            logger.info("Marked stale session %s as closed", session_id)

    async def shutdown(self) -> None:
        session_ids = [session.session_id for session in self._manager.list_sessions()]
        tasks = [
            asyncio.create_task(self.stop_session(session_id))
            for session_id in session_ids
        ]
        if not tasks:
            return

        results = await self._shutdown_with_timeout(tasks)
        for result in results:
            if isinstance(result, SessionNotFound):
                continue
            if isinstance(result, Exception):
                logger.warning("Stream session shutdown error: %s", result)

    async def _shutdown_with_timeout(self, tasks: list[asyncio.Task]) -> list:
        try:
            return await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=self._settings.stream_shutdown_timeout_seconds,
            )
        except asyncio.TimeoutError:
            for task in tasks:
                task.cancel()
            results = await asyncio.gather(*tasks, return_exceptions=True)
            logger.warning("Timed out while shutting down stream sessions")
            return results
