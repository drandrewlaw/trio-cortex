"""Authoritative camera pipeline registry.

One owner per ``camera_id``.  Same normalized source + different
``camera_id`` → rejected.  Shared ``MediaBuffer`` lives on the owner
runtime, not per-subscriber session.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, TYPE_CHECKING
from urllib.parse import urlparse

from cortex._singletons import Singleton
from cortex.metrics import get_metrics
from cortex.stream.media.source import MediaBuffer
from cortex.stream.providers.base import StreamProvider

if TYPE_CHECKING:
    from pipeline_unified import UnifiedPipeline

logger = logging.getLogger(__name__)


def _create_pipeline(camera_id: str) -> UnifiedPipeline | None:
    """Create and initialize the owner pipeline lazily."""
    try:
        from pipeline_unified import UnifiedPipeline
    except Exception:  # pragma: no cover - optional dependency at import time
        UnifiedPipeline = None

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


class SourceCollisionError(Exception):
    """Raised when two different camera_ids resolve to the same normalized source."""


@dataclass(slots=True, frozen=True)
class OwnerSourceSpec:
    """Conservative provider/source description for a registry-owned camera."""

    provider: str
    source_url: str
    normalized_source: str
    provider_data: dict[str, str] = field(default_factory=dict)


def normalize_source(source_url: str) -> str:
    """Conservative source fingerprinting.

    Strips query parameters and trailing slashes so that URLs that
    resolve to the same logical source are recognised as identical.
    This is deliberately conservative — only handles patterns that
    exist in the current provider set (YouTube watch URLs, RTSP URLs,
    plain HTTP URLs).
    """
    parsed = urlparse(source_url)
    if parsed.scheme == "earthcam":
        earthcam_key = parsed.netloc or parsed.path.strip("/")
        if earthcam_key:
            return f"earthcam://{earthcam_key}"
    # Normalise YouTube watch URLs to the video-id component only.
    if parsed.hostname in ("www.youtube.com", "youtube.com", "youtu.be"):
        if parsed.path == "/watch":
            # Extract the ``v`` query parameter — that is the true identity.
            from urllib.parse import parse_qs

            qs = parse_qs(parsed.query)
            video_ids = qs.get("v", [])
            if video_ids:
                return f"youtube:{video_ids[0]}"
        if parsed.path.startswith("/embed/") or parsed.path.startswith("/live/"):
            video_id = parsed.path.rsplit("/", 1)[-1].strip("/")
            if video_id:
                return f"youtube:{video_id}"
        # youtu.be short URLs
        if parsed.path and parsed.path != "/":
            return f"youtube:{parsed.path.strip('/')}"
    # Generic: scheme + host + path (no query, no fragment, no trailing slash).
    normalized = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
    return normalized


@dataclass
class CameraWorkerRuntime:
    """Running runtime owned by a single CameraOwnerRecord.

    Owns the shared ``MediaBuffer`` from the start so that many
    subscribers can read from the same buffer without per-session
    copies.
    """

    pipeline: Any
    media_buffer: MediaBuffer | None
    create_ingest_provider: Callable[[], Any] | None = None
    ingest_provider: Any = None
    ingest_task: asyncio.Task | None = None
    analysis_task: asyncio.Task | None = None
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def set_media_buffer(self, buf: MediaBuffer) -> None:
        if self.media_buffer is not None and buf is not self.media_buffer:
            raise RuntimeError(
                f"Cannot replace existing MediaBuffer on runtime "
                f"(existing={id(self.media_buffer)}, new={id(buf)})"
            )
        self.media_buffer = buf


@dataclass
class CameraOwnerRecord:
    """Control-plane record for one camera owner."""

    camera_id: str
    source_url: str
    normalized_source: str
    owner_source: OwnerSourceSpec
    runtime: CameraWorkerRuntime
    subscribers: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class CameraPipelineRegistry:
    """Authoritative registry keyed by ``camera_id``.

    Provides:
    - acquire-or-reuse owner
    - release subscriber
    - lookup by ``camera_id``
    - reject source collisions
    """

    def __init__(self) -> None:
        self._owners: dict[str, CameraOwnerRecord] = {}
        self._source_index: dict[str, str] = {}  # normalized_source → camera_id
        self._lock = threading.Lock()

    def owner_count(self) -> int:
        with self._lock:
            return len(self._owners)

    def active_stream_count(self) -> int:
        """Count owners with a connected ingest provider."""
        with self._lock:
            return sum(
                1
                for owner in self._owners.values()
                if owner.runtime.ingest_provider is not None
                and owner.runtime.ingest_provider.is_connected()
            )

    def get_owner(self, camera_id: str) -> CameraOwnerRecord | None:
        with self._lock:
            return self._owners.get(camera_id)

    def find_owner_by_normalized_source(
        self, normalized_source: str
    ) -> CameraOwnerRecord | None:
        """Look up an owner by its normalized source fingerprint."""
        with self._lock:
            camera_id = self._source_index.get(normalized_source)
            if camera_id is None:
                return None
            return self._owners.get(camera_id)

    def acquire(
        self,
        camera_id: str,
        source_url: str,
        pipeline: Any,
        media_buffer: MediaBuffer | None,
        owner_source: OwnerSourceSpec | None = None,
        create_ingest_provider: Callable[[], Any] | None = None,
        normalized_source: str | None = None,
    ) -> CameraOwnerRecord:
        """Acquire or reuse an owner for *camera_id*.

        - If an owner already exists for *camera_id*, return it and
          register the session as a subscriber (idempotent).
        - If another camera_id already maps to the same normalized
          source, raise :class:`SourceCollisionError`.
        - Otherwise create a new owner with a fresh runtime.
        """
        owner_source = owner_source or OwnerSourceSpec(
            provider="generic",
            source_url=source_url,
            normalized_source=normalized_source or normalize_source(source_url),
        )
        normalized = normalized_source or owner_source.normalized_source

        with self._lock:
            # Existing owner — reuse.
            existing = self._owners.get(camera_id)
            if existing is not None:
                if media_buffer is not None:
                    existing.runtime.set_media_buffer(media_buffer)
                if (
                    existing.runtime.create_ingest_provider is None
                    and create_ingest_provider is not None
                ):
                    existing.runtime.create_ingest_provider = create_ingest_provider
                metrics = get_metrics(camera_id)
                metrics.increment_dedup_prevented()
                return existing

            # Source collision check.
            collision_camera_id = self._source_index.get(normalized)
            if collision_camera_id is not None and collision_camera_id != camera_id:
                metrics = get_metrics(camera_id)
                metrics.increment_source_collision_rejected()
                raise SourceCollisionError(
                    f"Source collision: camera_id={camera_id!r} normalizes to "
                    f"{normalized!r} which is already owned by "
                    f"camera_id={collision_camera_id!r}"
                )

            # Create new owner.
            runtime = CameraWorkerRuntime(
                pipeline=pipeline,
                media_buffer=media_buffer,
                create_ingest_provider=create_ingest_provider,
            )
            owner = CameraOwnerRecord(
                camera_id=camera_id,
                source_url=source_url,
                normalized_source=normalized,
                owner_source=owner_source,
                runtime=runtime,
            )
            self._owners[camera_id] = owner
            self._source_index[normalized] = camera_id
            logger.info(
                "Created owner for camera_id=%s source=%s",
                camera_id,
                source_url,
            )
            return owner

    def ensure_pipeline(self, camera_id: str) -> UnifiedPipeline | None:
        """Initialize the shared owner pipeline exactly once."""
        with self._lock:
            owner = self._owners.get(camera_id)
            if owner is None:
                logger.warning(
                    "ensure_pipeline called for unknown camera_id=%s",
                    camera_id,
                )
                return None
            if owner.runtime.pipeline is not None:
                return owner.runtime.pipeline

        pipeline = _create_pipeline(camera_id)

        with self._lock:
            owner = self._owners.get(camera_id)
            if owner is None:
                return None
            if owner.runtime.pipeline is None:
                owner.runtime.pipeline = pipeline
            return owner.runtime.pipeline

    def ensure_ingest_provider(self, camera_id: str) -> StreamProvider | None:
        """Initialize the shared owner ingest provider exactly once."""
        with self._lock:
            owner = self._owners.get(camera_id)
            if owner is None:
                logger.warning(
                    "ensure_ingest_provider called for unknown camera_id=%s",
                    camera_id,
                )
                return None
            if owner.runtime.ingest_provider is None:
                create_fn = owner.runtime.create_ingest_provider
                if create_fn is None:
                    return None
                owner.runtime.ingest_provider = create_fn()
            return owner.runtime.ingest_provider

    def add_subscriber(self, camera_id: str, session_id: str) -> None:
        with self._lock:
            owner = self._owners.get(camera_id)
            if owner is None:
                logger.warning(
                    "add_subscriber called for unknown camera_id=%s",
                    camera_id,
                )
                return
            if session_id not in owner.subscribers:
                owner.subscribers.append(session_id)

        metrics = get_metrics(camera_id)
        metrics.set_active_owners(1)
        metrics.set_subscriber_count(len(owner.subscribers))

    def remove_subscriber(self, camera_id: str, session_id: str) -> None:
        """If last subscriber, reap the owner."""
        with self._lock:
            owner = self._owners.get(camera_id)
            if owner is None:
                return
            if session_id in owner.subscribers:
                owner.subscribers.remove(session_id)
            if not owner.subscribers:
                self._reap_owner_locked(camera_id, owner)

        metrics = get_metrics(camera_id)
        metrics.set_active_owners(1 if owner and owner.subscribers else 0)
        metrics.set_subscriber_count(len(owner.subscribers) if owner else 0)

    def reap_owner(self, camera_id: str) -> bool:
        """Reap a specific owner by *camera_id*.

        Returns ``True`` if an owner was found and reaped.
        """
        with self._lock:
            owner = self._owners.get(camera_id)
            if owner is None:
                return False
            self._reap_owner_locked(camera_id, owner)
        logger.info("Reaped owner for camera_id=%s", camera_id)
        return True

    def reap_stale_owners(self) -> list[str]:
        """Reap owners whose ingest and analysis tasks are both done (or absent).

        An owner is *stale* when it has no live async work and no subscribers.
        Returns the list of reaped ``camera_id`` values.
        """
        reaped: list[str] = []
        with self._lock:
            for camera_id, owner in list(self._owners.items()):
                if owner.subscribers:
                    continue
                rt = owner.runtime
                ingest_done = rt.ingest_task is None or rt.ingest_task.done()
                analysis_done = rt.analysis_task is None or rt.analysis_task.done()
                if ingest_done and analysis_done:
                    self._reap_owner_locked(camera_id, owner)
                    reaped.append(camera_id)
        for camera_id in reaped:
            logger.info("Reaped stale owner for camera_id=%s", camera_id)
        return reaped

    def reap_all_owners(self) -> list[str]:
        """Reap every owner unconditionally.

        Used during restart cleanup to guarantee a clean slate so that
        the at-most-one-owner-per-camera invariant holds after re-registering.
        Returns the list of reaped ``camera_id`` values.
        """
        reaped: list[str] = []
        with self._lock:
            for camera_id, owner in list(self._owners.items()):
                self._reap_owner_locked(camera_id, owner)
                reaped.append(camera_id)
        for camera_id in reaped:
            logger.info("Reaped owner on restart cleanup for camera_id=%s", camera_id)
        return reaped

    def _reap_owner_locked(self, camera_id: str, owner: CameraOwnerRecord) -> None:
        self._owners.pop(camera_id, None)
        self._source_index.pop(owner.normalized_source, None)
        analysis_task = owner.runtime.analysis_task
        if analysis_task is not None and not analysis_task.done():
            analysis_task.cancel()
        owner.runtime.analysis_task = None
        ingest_task = owner.runtime.ingest_task
        if ingest_task is not None and not ingest_task.done():
            ingest_task.cancel()
        owner.runtime.ingest_task = None
        pipeline = owner.runtime.pipeline
        if pipeline is not None and hasattr(pipeline, "finish"):
            pipeline.finish()


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_registry = Singleton(CameraPipelineRegistry)

get_registry = _registry.get
reset_registry = _registry.reset
