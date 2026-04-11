from __future__ import annotations

WEATHER_CACHE_TTL = 1800  # 30 minutes
CONTEXT_CACHE_TTL = 300  # 5 minutes

_cache: dict[str, dict] = {}
