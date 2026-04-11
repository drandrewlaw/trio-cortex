from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

logger = logging.getLogger("cortex.context.plugins")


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
