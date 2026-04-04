"""Context Enrichment — parallel perception source alongside YOLO + V-JEPA.

Provides structured context to VLM for smarter scene understanding.
Context is assembled from multiple sources with provenance tracking.

Sources:
  - user:    provided during camera setup (scene_type, purpose, notes)
  - auto:    detected by system (location, timezone, scene classification)
  - api:     external APIs (weather, time)
  - knowledge: accumulated from Knowledge layer (regulars, patterns, trends)

Architecture:
  YOLO (objects) ─┐
  V-JEPA (change) ┼──► TRIGGER ──► VLM ──► Knowledge
  Context (this)  ─┘       ▲                    │
                           └────────────────────┘
                           feedback via Knowledge
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta

logger = logging.getLogger("trio.context")

WEATHER_CACHE_TTL = 1800  # 30 minutes
CONTEXT_CACHE_TTL = 300  # 5 minutes

# Per-scene-type directives — tells VLM what to focus on
SCENE_DIRECTIVES = {
    "residential": [
        "Report unknown persons or vehicles not previously seen",
        "Note package deliveries and their carriers",
        "Flag anyone lingering without clear purpose",
    ],
    "parking": [
        "Track vehicle arrivals and departures with make/model/color",
        "Note persons approaching vehicles (potential break-in vs owner)",
        "Flag vehicles in handicapped spots without placards",
    ],
    "retail": [
        "Count customer entries and exits with direction",
        "Note demographic mix (age, gender) for analytics",
        "Flag loitering, shoplifting behavior, or disturbances",
    ],
    "security": [
        "Monitor for unauthorized access and tailgating",
        "Track badge-less individuals near restricted areas",
        "Flag propped doors and unusual after-hours activity",
    ],
    "traffic": [
        "Count pedestrians and vehicles with direction of travel",
        "Note congestion, accidents, or unusual gathering",
        "Track public transit (buses, taxis) patterns",
    ],
    "default": [
        "Report what is NEW, DIFFERENT, or UNUSUAL",
        "Describe people (age, clothing, items carried) and vehicles (make, model, color)",
        "Note any security-relevant activity",
    ],
}

# Camera location registry
CAMERA_LOCATIONS = {
    "cam_timessquare": {
        "location": "New York, NY",
        "timezone": "America/New_York",
        "tz_offset": -4,
        "scene_type": "traffic",
        "context_hints": ["tourist area", "24/7 activity", "NYPD presence"],
        "source": "auto",
    },
    "cam_taipei": {
        "location": "Taipei, Taiwan",
        "timezone": "Asia/Taipei",
        "tz_offset": 8,
        "scene_type": "traffic",
        "context_hints": ["temple area", "scooter traffic", "tropical climate"],
        "source": "auto",
    },
    "cam_dublin_templebar": {
        "location": "Dublin, Ireland",
        "timezone": "Europe/Dublin",
        "tz_offset": 1,
        "scene_type": "retail",
        "context_hints": ["pub district", "tourist area", "cobblestone street"],
        "source": "auto",
    },
    "cam_bikeshop": {
        "location": "Marco Island, FL",
        "timezone": "America/New_York",
        "tz_offset": -4,
        "scene_type": "parking",
        "context_hints": ["bike shop", "beach town", "seasonal tourism"],
        "source": "auto",
    },
    "cam_midway_airport": {
        "location": "Chicago, IL",
        "timezone": "America/Chicago",
        "tz_offset": -5,
        "scene_type": "security",
        "context_hints": ["runway view", "flight operations", "weather-sensitive"],
        "source": "auto",
    },
    "cam_home_front": {
        "location": "San Francisco Bay Area, CA",
        "timezone": "America/Los_Angeles",
        "tz_offset": -7,
        "scene_type": "residential",
        "context_hints": ["suburban", "quiet neighborhood"],
        "source": "auto",
    },
}

# Scene type → recommended context plugins (static mapping)
# Future: LLM auto-discovers which plugins it needs (MCP-style tool-use)
SCENE_PLUGINS: dict[str, list[str]] = {
    "residential": ["weather"],
    "parking": ["weather"],
    "retail": ["weather", "business_hours"],
    "security": ["weather", "access_control"],
    "traffic": ["weather", "traffic_incidents"],
    "airport": ["weather", "flight_schedule"],
    "warehouse": ["weather", "shipping_schedule"],
    "default": ["weather"],
}


def _fetch_plugin_data(plugin_name: str, location: str) -> dict | None:
    """Fetch data from a context plugin. Returns dict or None if unavailable."""
    if plugin_name == "weather":
        data = _fetch_weather(location)
        return {"type": "weather", "source": "api:wttr.in", **data} if data else None

    if plugin_name == "business_hours":
        # Simple heuristic — could be replaced with Google Places API
        # Note: uses UTC hour; caller should pass camera's local time for accuracy
        hour = datetime.now(timezone.utc).hour
        is_open = 8 <= hour <= 21  # rough estimate, UTC-based
        return {
            "type": "business_hours",
            "source": "heuristic",
            "is_open": is_open,
            "typical_hours": "8 AM - 9 PM (estimate)",
        }

    # Plugins not yet implemented — return None (graceful degradation)
    # Future: flight_schedule, access_control, shipping_schedule, traffic_incidents
    logger.debug("Plugin '%s' not yet implemented", plugin_name)
    return None


_cache: dict[str, dict] = {}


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
                "condition": current.get("weatherDesc", [{}])[0].get("value", "?"),
                "humidity": current.get("humidity", "?"),
                "precip_mm": current.get("precipMM", "0"),
            }
    except Exception as e:
        logger.debug("Weather fetch failed for %s: %s", location, e)
        return {}


def _get_knowledge_context(camera_id: str) -> dict:
    """Pull accumulated knowledge from DB for context enrichment."""
    from cortex.pg import db_conn

    try:
        with db_conn() as conn:
            # Known regulars
            regulars = []
            rows = conn.execute(
                "SELECT display_name, entity_type, times_seen FROM tracked_entities "
                "WHERE camera_id=? AND is_regular=1 ORDER BY times_seen DESC LIMIT 5",
                (camera_id,),
            ).fetchall()
            for name, etype, seen in rows:
                regulars.append(
                    {
                        "name": name,
                        "type": etype,
                        "times_seen": seen,
                        "source": "knowledge",
                    }
                )

            # Recent observations (last 3)
            recent = []
            rows = conn.execute(
                "SELECT timestamp, description, people_count, vehicle_count FROM observations "
                "WHERE camera_id=? ORDER BY timestamp DESC LIMIT 3",
                (camera_id,),
            ).fetchall()
            for ts, desc, ppl, veh in rows:
                recent.append(
                    {
                        "time": ts.strftime("%H:%M")
                        if hasattr(ts, "strftime")
                        else (str(ts)[11:16] if ts and len(str(ts)) > 16 else ""),
                        "summary": (desc or "")[:80],
                        "people": ppl or 0,
                        "vehicles": veh or 0,
                    }
                )

            # People/vehicle trend (last 10 observations)
            trend_rows = conn.execute(
                "SELECT people_count, vehicle_count FROM observations "
                "WHERE camera_id=? ORDER BY timestamp DESC LIMIT 10",
                (camera_id,),
            ).fetchall()
            if len(trend_rows) >= 3:
                avg_ppl = sum(r[0] or 0 for r in trend_rows) / len(trend_rows)
                avg_veh = sum(r[1] or 0 for r in trend_rows) / len(trend_rows)
                trend = f"avg {avg_ppl:.0f} people, {avg_veh:.0f} vehicles over last {len(trend_rows)} observations"
            else:
                trend = "insufficient data"

            # Total observation count
            total = conn.execute(
                "SELECT COUNT(*) FROM observations WHERE camera_id=?", (camera_id,)
            ).fetchone()[0]

            return {
                "regulars": regulars,
                "recent_events": recent,
                "trend": trend,
                "total_observations": total,
            }
    except Exception as e:
        logger.debug("Knowledge context fetch failed: %s", e)
        return {}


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


# Legacy compatibility
@dataclass
class SceneContext:
    """Legacy compatibility wrapper."""

    camera_id: str
    location: str = ""
    timezone_offset: int = 0
    local_time: str = ""
    weather: str = ""
    weather_detail: dict = field(default_factory=dict)
    scene_hints: list[str] = field(default_factory=list)
    last_updated: float = 0.0


def get_context(camera_id: str) -> SceneContext:
    """Legacy API — returns SceneContext for backward compatibility."""
    ctx = build_context(camera_id)
    temporal = ctx.get("temporal", {})
    weather = ctx.get("weather", {})
    scene = ctx.get("scene", {})
    loc_info = CAMERA_LOCATIONS.get(camera_id, {})

    w_str = ""
    if weather.get("condition"):
        w_str = f"{weather['condition']}, {weather.get('temp_c', '?')}°C"

    return SceneContext(
        camera_id=camera_id,
        location=scene.get("location", ""),
        timezone_offset=loc_info.get("tz_offset", 0),
        local_time=temporal.get("local_time", ""),
        weather=w_str,
        weather_detail=weather,
        scene_hints=scene.get("hints", []),
        last_updated=ctx.get("_ts", 0),
    )
