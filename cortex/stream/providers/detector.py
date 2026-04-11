"""Single source of truth for URL → provider mapping."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

from cortex.orchestrator.camera_registry import OwnerSourceSpec
from cortex.stream.exceptions import StreamResolutionError
from cortex.stream.types import ProviderType


class ProviderDetector:
    """Determines provider type and builds owner specs from URLs."""

    @dataclass(frozen=True)
    class _Resolution:
        provider_type: ProviderType | None
        provider: str
        normalized_source: str
        provider_data: dict[str, str] | None = None

    @staticmethod
    def _resolve(url: str) -> _Resolution:
        earthcam_prefix = "earthcam://"
        if url.startswith(earthcam_prefix):
            earthcam_key = url.removeprefix(earthcam_prefix).strip("/")
            if not earthcam_key:
                raise StreamResolutionError("EarthCam source is missing camera key")
            return ProviderDetector._Resolution(
                provider_type=ProviderType.HTTP_MPEGTS,
                provider="earthcam",
                normalized_source=f"earthcam://{earthcam_key}",
                provider_data={"earthcam_key": earthcam_key},
            )

        youtube_id = ProviderDetector.extract_youtube_video_id(url)
        if youtube_id:
            return ProviderDetector._Resolution(
                provider_type=ProviderType.YOUTUBE,
                provider="youtube",
                normalized_source=f"youtube:{youtube_id}",
                provider_data={"youtube_id": youtube_id},
            )

        if url.startswith(("rtsp://", "rtsps://")):
            return ProviderDetector._Resolution(
                provider_type=ProviderType.RTSP,
                provider="rtsp",
                normalized_source=url.rstrip("/"),
                provider_data={"rtsp_url": url},
            )

        parsed = urlparse(url)
        if parsed.scheme in {"http", "https"}:
            return ProviderDetector._Resolution(
                provider_type=ProviderType.HTTP_MPEGTS,
                provider="hls",
                normalized_source=f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}",
                provider_data={"hls_url": url},
            )

        return ProviderDetector._Resolution(
            provider_type=None,
            provider="generic",
            normalized_source=url.rstrip("/"),
        )

    @staticmethod
    def detect(url: str) -> ProviderType:
        """Return ProviderType for a URL. Raises StreamResolutionError if unknown."""
        resolution = ProviderDetector._resolve(url)
        if resolution.provider_type is None:
            raise StreamResolutionError(f"Cannot detect provider for URL: {url}")
        return resolution.provider_type

    @staticmethod
    def build_owner_spec(url: str) -> OwnerSourceSpec:
        """Build a full OwnerSourceSpec from a URL (for camera registry)."""
        resolution = ProviderDetector._resolve(url)
        return OwnerSourceSpec(
            provider=resolution.provider,
            source_url=url,
            normalized_source=resolution.normalized_source,
            provider_data=resolution.provider_data,
        )

    @staticmethod
    def extract_youtube_video_id(source_url: str) -> str | None:
        """Extract YouTube video ID from various URL formats."""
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
