"""External Context Augmentation — pulls real-world data to enhance scene understanding.

Given a camera's location and scene type, fetches relevant external context:
- Weather (temperature, conditions, precipitation)
- Local time and timezone
- Scene-specific context (airport → flights, retail → business hours)

This context is injected into VLM prompts and Synthesis insights,
enabling causal attribution: "foot traffic down 40% — note: heavy rain since 13:30."

Uses free APIs only (wttr.in for weather, no API keys needed).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta

logger = logging.getLogger("trio.context")

# Cache duration for external API calls
WEATHER_CACHE_TTL = 1800  # 30 minutes
CONTEXT_CACHE_TTL = 300   # 5 minutes


@dataclass
class SceneContext:
    """External context for a camera scene."""
    camera_id: str
    location: str = ""           # "New York, NY" or "Taipei, Taiwan"
    timezone_offset: int = 0     # hours from UTC
    local_time: str = ""         # "14:30 Wednesday"
    weather: str = ""            # "Rain, 18°C, 28mm/hr"
    weather_detail: dict = field(default_factory=dict)
    scene_hints: list[str] = field(default_factory=list)  # scene-specific context
    last_updated: float = 0.0


# Camera location registry — maps camera_id to location info
CAMERA_LOCATIONS = {
    "cam_timessquare": {
        "location": "New York",
        "timezone": -4,
        "scene_type": "public plaza",
        "context_hints": ["tourist area", "24/7 activity", "NYPD presence"],
    },
    "cam_taipei": {
        "location": "Taipei",
        "timezone": 8,
        "scene_type": "urban street",
        "context_hints": ["temple area", "scooter traffic", "tropical climate"],
    },
    "cam_dublin_templebar": {
        "location": "Dublin",
        "timezone": 1,
        "scene_type": "nightlife street",
        "context_hints": ["pub district", "tourist area", "cobblestone street"],
    },
    "cam_bikeshop": {
        "location": "Marco Island",
        "timezone": -4,
        "scene_type": "retail parking",
        "context_hints": ["bike shop", "beach town", "seasonal tourism"],
    },
    "cam_midway_airport": {
        "location": "Chicago",
        "timezone": -5,
        "scene_type": "airport",
        "context_hints": ["runway view", "flight operations", "weather-sensitive"],
    },
    "cam_home_front": {
        "location": "San Francisco Bay Area",
        "timezone": -7,
        "scene_type": "residential driveway",
        "context_hints": ["suburban", "quiet neighborhood"],
    },
}

_cache: dict[str, SceneContext] = {}


def _fetch_weather(location: str) -> dict:
    """Fetch weather from wttr.in (free, no API key)."""
    import urllib.request
    try:
        url = f"https://wttr.in/{location}?format=j1"
        req = urllib.request.Request(url, headers={"User-Agent": "Trio/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            current = data.get("current_condition", [{}])[0]
            return {
                "temp_c": current.get("temp_C", "?"),
                "feels_like_c": current.get("FeelsLikeC", "?"),
                "condition": current.get("weatherDesc", [{}])[0].get("value", "?"),
                "humidity": current.get("humidity", "?"),
                "wind_kmph": current.get("windspeedKmph", "?"),
                "precip_mm": current.get("precipMM", "0"),
                "visibility_km": current.get("visibility", "?"),
                "uv_index": current.get("uvIndex", "?"),
            }
    except Exception as e:
        logger.debug("Weather fetch failed for %s: %s", location, e)
        return {}


def get_context(camera_id: str) -> SceneContext:
    """Get external context for a camera (cached)."""
    now = time.time()

    # Return cached if fresh
    if camera_id in _cache:
        cached = _cache[camera_id]
        if now - cached.last_updated < CONTEXT_CACHE_TTL:
            return cached

    loc_info = CAMERA_LOCATIONS.get(camera_id, {})
    if not loc_info:
        return SceneContext(camera_id=camera_id)

    location = loc_info.get("location", "")
    tz_offset = loc_info.get("timezone", 0)
    local_dt = datetime.now(timezone.utc) + timedelta(hours=tz_offset)

    ctx = SceneContext(
        camera_id=camera_id,
        location=location,
        timezone_offset=tz_offset,
        local_time=local_dt.strftime("%H:%M %A"),
    )

    # Fetch weather (with its own cache)
    weather_cache_key = f"_weather_{camera_id}"
    if weather_cache_key in _cache and now - _cache[weather_cache_key].last_updated < WEATHER_CACHE_TTL:
        ctx.weather_detail = _cache[weather_cache_key].weather_detail
    else:
        weather = _fetch_weather(location)
        if weather:
            ctx.weather_detail = weather
            # Cache weather separately
            w_ctx = SceneContext(camera_id=weather_cache_key, weather_detail=weather, last_updated=now)
            _cache[weather_cache_key] = w_ctx

    # Format weather string
    w = ctx.weather_detail
    if w:
        parts = [w.get("condition", ""), f"{w.get('temp_c', '?')}°C"]
        precip = float(w.get("precip_mm", 0))
        if precip > 0.5:
            parts.append(f"precip {precip}mm")
        ctx.weather = ", ".join(parts)

    # Scene hints
    ctx.scene_hints = loc_info.get("context_hints", [])

    ctx.last_updated = now
    _cache[camera_id] = ctx
    return ctx


def format_context_for_vlm(camera_id: str) -> str:
    """Format external context as a string for VLM prompt injection."""
    ctx = get_context(camera_id)
    if not ctx.location:
        return ""

    parts = [f"Location: {ctx.location}"]
    if ctx.local_time:
        parts.append(f"Local time: {ctx.local_time}")
    if ctx.weather:
        parts.append(f"Weather: {ctx.weather}")
    if ctx.scene_hints:
        parts.append(f"Scene context: {', '.join(ctx.scene_hints)}")

    return " | ".join(parts)


def format_context_for_insight(camera_id: str) -> str:
    """Format context for insight attribution (shorter, focused on causally relevant factors)."""
    ctx = get_context(camera_id)
    if not ctx.weather_detail:
        return ""

    w = ctx.weather_detail
    parts = []

    # Weather conditions that affect foot traffic
    condition = w.get("condition", "").lower()
    try:
        precip = float(w.get("precip_mm", 0))
    except (ValueError, TypeError):
        precip = 0
    try:
        temp = int(float(w.get("temp_c", 20)))
    except (ValueError, TypeError):
        temp = 20

    if precip > 5:
        parts.append(f"heavy rain ({precip}mm)")
    elif precip > 1:
        parts.append(f"rain ({precip}mm)")
    if "snow" in condition:
        parts.append("snow")
    if temp > 35:
        parts.append(f"extreme heat ({temp}°C)")
    elif temp < 0:
        parts.append(f"freezing ({temp}°C)")

    if ctx.local_time:
        parts.append(f"local {ctx.local_time}")

    return ", ".join(parts) if parts else ""
