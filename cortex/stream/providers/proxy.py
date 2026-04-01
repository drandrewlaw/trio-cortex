"""Proxy policy resolution for stream fetching."""

from __future__ import annotations

from typing import Any

from cortex.stream.types import ProxyConfig


def resolve_proxy_config(settings_obj: Any | None = None) -> ProxyConfig | None:
    """Resolve the runtime wireproxy strategy for yt-dlp requests."""
    if settings_obj is None:
        return None

    proxy_url = getattr(settings_obj, "wireproxy_http_url", None)
    if not isinstance(proxy_url, str):
        return None

    proxy_url = proxy_url.strip()
    if not proxy_url:
        return None

    return ProxyConfig(
        provider="wireproxy",
        proxy_url=proxy_url,
        headers={},
        fallback_to_direct=True,
    )
