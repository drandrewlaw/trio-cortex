from __future__ import annotations

import asyncio
import logging
from urllib.parse import parse_qs, urlparse

from cortex.orchestrator.analysis_bridge import AnalysisBridge
from cortex.orchestrator.camera_registry import OwnerSourceSpec, get_registry
from cortex.stream.config import StreamSettings
from cortex.stream.exceptions import (
    CameraIngestConflict,
    SessionNotFound,
    StreamError,
    StreamResolutionError,
)
from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.earthcam import EarthCamIngestProvider
from cortex.stream.providers.ffmpeg_http import FfmpegHttpIngest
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
# Keep these imports reachable — tests monkeypatch them on this module.
_LEGACY_WHIP_RUNTIME_SYMBOLS = (apply_decoder_bypass, start_orphan_reaper)
_BOOT_OWNER_PROVIDERS = frozenset({"earthcam", "youtube", "hls", "rtsp"})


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
        if url.startswith("earthcam://") or url.startswith(("http://", "https://")):
            return ProviderType.HTTP_MPEGTS
        raise StreamResolutionError(f"Cannot detect provider for URL: {url}")

    @staticmethod
    def _extract_youtube_video_id(source_url: str) -> str | None:
        parsed = urlparse(source_url)
        hostname = (parsed.hostname or "").lower()
        if hostname not in {"youtube.com", "www.youtube.com", "youtu.be"}:
            return None
        if hostname == "youtu.be":
            return parsed.path.strip("/") or None
        if parsed.path == "/watch":
            video_ids = parse_qs(parsed.query).get("v", [])
            return video_ids[0] if video_ids else None
        if parsed.path.startswith("/embed/") or parsed.path.startswith("/live/"):
            return parsed.path.rsplit("/", 1)[-1].strip("/") or None
        return None

    def _build_owner_source_spec(self, source_url: str) -> OwnerSourceSpec:
        if source_url.startswith("earthcam://"):
            earthcam_key = source_url.removeprefix("earthcam://").strip("/")
            if not earthcam_key:
                raise StreamResolutionError("EarthCam source is missing camera key")
            normalized_source = f"earthcam://{earthcam_key}"
            return OwnerSourceSpec(
                provider="earthcam",
                source_url=source_url,
                normalized_source=normalized_source,
                provider_data={"earthcam_key": earthcam_key},
            )

        youtube_id = self._extract_youtube_video_id(source_url)
        if youtube_id:
            return OwnerSourceSpec(
                provider="youtube",
                source_url=source_url,
                normalized_source=f"youtube:{youtube_id}",
                provider_data={"youtube_id": youtube_id},
            )

        if source_url.startswith(("rtsp://", "rtsps://")):
            return OwnerSourceSpec(
                provider="rtsp",
                source_url=source_url,
                normalized_source=source_url.rstrip("/"),
                provider_data={"rtsp_url": source_url},
            )

        parsed = urlparse(source_url)
        if parsed.scheme in {"http", "https"}:
            return OwnerSourceSpec(
                provider="hls",
                source_url=source_url,
                normalized_source=f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}",
                provider_data={"hls_url": source_url},
            )

        return OwnerSourceSpec(
            provider="generic",
            source_url=source_url,
            normalized_source=source_url.rstrip("/"),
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
    ):
        if owner_source.provider == "youtube":
            return YouTubeProvider(
                owner_source.source_url, media_buffer, self._settings
            )
        if owner_source.provider == "rtsp":
            return RTSPProvider(owner_source.source_url, media_buffer, self._settings)
        if owner_source.provider == "hls":
            return FfmpegHttpIngest(
                owner_source.source_url,
                media_buffer,
                settings=self._settings,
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
    ):
        owner_source = self._build_owner_source_spec(source_url)
        owner_media_buffer = media_buffer or self._make_owner_media_buffer()
        create_ingest_provider = None
        if owner_source.provider in {"earthcam", "youtube", "hls", "rtsp"}:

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

    def create_owner_ingest(self, camera_id: str):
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

            owner_source = self._build_owner_source_spec(source_url)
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
                    provider_type = self._detect_provider(source_url)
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
        owner_source = self._build_owner_source_spec(source_url)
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

        if owner is not None and not needs_start:
            session = self._manager.create_session(
                source_url, provider_type, media_buffer=shared_buffer
            )
            session.provider_handle = shared_provider
            session.transition_to(SessionState.CONNECTING)
            session.transition_to(SessionState.ACTIVE)
        else:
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

                registry.add_subscriber(effective_camera_id, session.session_id)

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
                registry.reap_owner(effective_camera_id)
                raise StreamError(session.error) from exc
            except StreamResolutionError:
                session.error = "Failed to resolve stream URL"
                if session.state != SessionState.ACTIVE:
                    session.transition_to(SessionState.FAILED)
                if provider is not None:
                    await self._stop_provider_for_failed_session(session, provider)
                self._manager.close_session(session.session_id)
                registry.reap_owner(effective_camera_id)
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
                registry.reap_owner(effective_camera_id)
                raise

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
        dedup_camera_id = session.metadata.get("dedup_camera_id")

        should_stop_provider = True
        provider_to_stop = None

        if dedup_camera_id is not None:
            registry = get_registry()
            owner = registry.get_owner(dedup_camera_id)
            if owner is not None:
                other_subscribers = [s for s in owner.subscribers if s != session_id]
                if other_subscribers:
                    should_stop_provider = False
                else:
                    provider_to_stop = owner.runtime.ingest_provider

        await self.detach_analysis(session_id)

        if dedup_camera_id is not None:
            if should_stop_provider and provider_to_stop is not None:
                await provider_to_stop.stop()
            session.provider_handle = None
        else:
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
