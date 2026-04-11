from __future__ import annotations

import logging
import time
from datetime import datetime, timezone, timedelta

from cortex.context.cache import CONTEXT_CACHE_TTL, WEATHER_CACHE_TTL, _cache
from cortex.context.locations import CAMERA_LOCATIONS
from cortex.context.plugins import _fetch_plugin_data, _get_knowledge_context
from cortex.context.types import SCENE_DIRECTIVES, SCENE_PLUGINS, EnrichmentContext

logger = logging.getLogger("cortex.context.builder")


def build_context(camera_id: str, camera_name: str = "") -> dict:
    """Build structured context block for VLM prompt.

    Returns a JSON-serializable dict with source provenance on each field.
    """
    now = time.time()

    # Check cache
    cache_key = f"ctx_{camera_id}"
    if (
        cache_key in _cache
        and now - _cache[cache_key].get("_ts", 0) < CONTEXT_CACHE_TTL
    ):
        return _cache[cache_key]

    loc_info = CAMERA_LOCATIONS.get(camera_id, {})
    scene_type = loc_info.get("scene_type", "default")

    # Compute local time with proper DST handling
    tz_name = loc_info.get("timezone", "")
    tz_offset = loc_info.get("tz_offset", 0)
    try:
        from zoneinfo import ZoneInfo

        local_dt = (
            datetime.now(ZoneInfo(tz_name)) if tz_name else datetime.now(timezone.utc)
        )
    except Exception:
        tz_offset = loc_info.get("tz_offset", 0)
        local_dt = datetime.now(timezone.utc) + timedelta(hours=tz_offset)

    # Scene (static)
    scene = {
        "type": scene_type,
        "type_source": loc_info.get("source", "auto"),
        "location": loc_info.get("location", ""),
        "location_source": loc_info.get("source", "auto"),
        "camera_name": camera_name or camera_id,
        "hints": loc_info.get("context_hints", []),
    }

    # Temporal
    temporal = {
        "local_time": local_dt.strftime("%I:%M %p %A"),
        "timezone": loc_info.get("timezone", f"UTC{tz_offset:+d}"),
        "hour": local_dt.hour,
        "is_daytime": 6 <= local_dt.hour <= 20,
        "is_weekend": local_dt.weekday() >= 5,
        "source": "system",
    }

    # Plugins (static mapping by scene type)
    location = loc_info.get("location", "")
    recommended_plugins = SCENE_PLUGINS.get(scene_type, SCENE_PLUGINS["default"])
    plugins = {}
    weather = {}
    for plugin_name in recommended_plugins:
        plugin_cache_key = f"_plugin_{camera_id}_{plugin_name}"
        ttl = WEATHER_CACHE_TTL if plugin_name == "weather" else CONTEXT_CACHE_TTL
        if (
            plugin_cache_key in _cache
            and now - _cache[plugin_cache_key].get("_ts", 0) < ttl
        ):
            plugin_data = _cache[plugin_cache_key].get("data")
        else:
            try:
                plugin_data = (
                    _fetch_plugin_data(plugin_name, location) if location else None
                )
            except Exception as e:
                logger.warning("Plugin '%s' error: %s", plugin_name, e)
                plugin_data = None
            if plugin_data:
                _cache[plugin_cache_key] = {"data": plugin_data, "_ts": now}
        if plugin_data:
            plugins[plugin_name] = plugin_data
            if plugin_name == "weather":
                weather = plugin_data

    # Knowledge (from DB — accumulated learning)
    knowledge = _get_knowledge_context(camera_id)
    if knowledge:
        knowledge["source"] = "knowledge"

    # Directives (per scene type)
    directives = SCENE_DIRECTIVES.get(scene_type, SCENE_DIRECTIVES["default"])

    ctx = {
        "scene": scene,
        "temporal": temporal,
        "weather": weather,
        "plugins": plugins,
        "knowledge": knowledge,
        "directives": directives,
        "_ts": now,
    }

    _cache[cache_key] = ctx
    return ctx


def format_context_for_vlm(camera_id: str, camera_name: str = "") -> str:
    """Format context as a concise string for VLM prompt injection (~300 tokens max)."""
    ctx = build_context(camera_id, camera_name)

    parts = []

    # Scene
    scene = ctx.get("scene", {})
    if scene.get("location"):
        parts.append(f"LOCATION: {scene['location']} ({scene.get('type', '')})")

    # Time
    temporal = ctx.get("temporal", {})
    if temporal.get("local_time"):
        tz = temporal.get("timezone", "")
        parts.append(f"TIME: {temporal['local_time']} ({tz})")

    # Weather
    weather = ctx.get("weather", {})
    if weather.get("condition"):
        w_str = f"{weather['condition']}, {weather.get('temp_c', '?')}°C"
        precip = float(weather.get("precip_mm", 0) or 0)
        if precip > 0.5:
            w_str += f", rain {precip}mm"
        parts.append(f"WEATHER: {w_str}")

    # Plugin data (non-weather)
    plugins = ctx.get("plugins", {})
    for pname, pdata in plugins.items():
        if pname == "weather":
            continue  # already handled above
        if pname == "business_hours" and pdata:
            status = "OPEN" if pdata.get("is_open") else "CLOSED"
            parts.append(
                f"BUSINESS: {status} (typical: {pdata.get('typical_hours', '')})"
            )

    # Knowledge — regulars
    knowledge = ctx.get("knowledge", {})
    regulars = knowledge.get("regulars", [])
    if regulars:
        reg_str = ", ".join(f"{r['name']} ({r['times_seen']}x)" for r in regulars[:3])
        parts.append(f"KNOWN REGULARS: {reg_str}")

    # Knowledge — trend
    trend = knowledge.get("trend", "")
    if trend and "insufficient" not in trend:
        parts.append(f"RECENT TREND: {trend}")

    # Directives
    directives = ctx.get("directives", [])
    if directives:
        parts.append(f"FOCUS: {'; '.join(directives[:2])}")

    return " | ".join(parts)


def format_context_for_insight(camera_id: str) -> str:
    """Format context for insight attribution (shorter, causal factors only)."""
    ctx = build_context(camera_id)
    parts = []

    weather = ctx.get("weather", {})
    if weather:
        condition = weather.get("condition", "").lower()
        precip = float(weather.get("precip_mm", 0) or 0)
        temp = int(float(weather.get("temp_c", 20) or 20))
        if precip > 5:
            parts.append(f"heavy rain ({precip}mm)")
        elif precip > 1:
            parts.append(f"rain ({precip}mm)")
        if temp > 35:
            parts.append(f"extreme heat ({temp}°C)")
        elif temp < 0:
            parts.append(f"freezing ({temp}°C)")

    temporal = ctx.get("temporal", {})
    if temporal.get("local_time"):
        parts.append(f"local {temporal['local_time']}")

    return ", ".join(parts) if parts else ""


def get_context(camera_id: str) -> EnrichmentContext:
    """Legacy API — returns EnrichmentContext for backward compatibility."""
    ctx = build_context(camera_id)
    temporal = ctx.get("temporal", {})
    weather = ctx.get("weather", {})
    scene = ctx.get("scene", {})
    loc_info = CAMERA_LOCATIONS.get(camera_id, {})

    w_str = ""
    if weather.get("condition"):
        w_str = f"{weather['condition']}, {weather.get('temp_c', '?')}°C"

    return EnrichmentContext(
        camera_id=camera_id,
        location=scene.get("location", ""),
        timezone_offset=loc_info.get("tz_offset", 0),
        local_time=temporal.get("local_time", ""),
        weather=w_str,
        weather_detail=weather,
        scene_hints=scene.get("hints", []),
        last_updated=ctx.get("_ts", 0),
    )
