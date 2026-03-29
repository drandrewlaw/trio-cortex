"""Intelligence API — serves KG memory data (semantic, episodic, patterns).

Reads from trio-cortex/memory_store (or trio-kg/memory_store as fallback) to serve:
- Known entities (vehicles, persons) with sighting history
- Activity timeline (episodic events)
- Detected patterns (routines, anomalies)
- Scene-specific intelligence briefs

Data is scene-aware: home shows visitors/vehicles/anomalies,
retail shows demographics/ASP, security shows incidents.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request

logger = logging.getLogger("trio.intelligence")

router = APIRouter(prefix="/api/intelligence", tags=["intelligence"])

# KG memory store path — now directly in trio-cortex
# intelligence.py → routers/ → api/ → trio-cortex/
_CORTEX_ROOT = Path(__file__).resolve().parent.parent.parent
_PROJECT_ROOT = _CORTEX_ROOT.parent

# Try local memory_store first (now in trio-cortex), fall back to legacy paths
_MEMORY_STORE_CANDIDATES = [
    _CORTEX_ROOT / "memory_store",
    _PROJECT_ROOT / "trio-cortex" / "memory_store",
    _PROJECT_ROOT / "trio-kg" / "memory_store",
]


def _get_memory_store() -> Path | None:
    """Return the first existing memory_store directory, or None."""
    for candidate in _MEMORY_STORE_CANDIDATES:
        if candidate.is_dir():
            return candidate
    return None


def _utc_hours_to_local(utc_hours: list[int]) -> list[int]:
    """Convert a list of UTC hour numbers to local timezone hours."""
    if not utc_hours:
        return []
    now = datetime.now(timezone.utc)
    local_offset_hours = round((datetime.now().astimezone().utcoffset().total_seconds()) / 3600)
    return sorted(set((h + local_offset_hours) % 24 for h in utc_hours))


def _get_db_path() -> str:
    """Get the database path."""
    import os
    return os.environ.get("TRIO_DB_PATH",
        str(Path(__file__).resolve().parent.parent.parent.parent / "trio-core" / "data" / "trio_console.db"))


from contextlib import contextmanager

@contextmanager
def _db_conn():
    """SQLite connection context manager — auto-closes on exit."""
    import sqlite3
    conn = sqlite3.connect(_get_db_path())
    try:
        yield conn
    finally:
        conn.close()


def _load_json(filename: str) -> dict | list:
    """Load a JSON file from the memory store."""
    store_dir = _get_memory_store()
    if store_dir is None:
        logger.warning("No memory_store found in trio-cortex or trio-kg")
        return {} if filename.endswith(".json") else []
    path = store_dir / filename
    if not path.exists():
        return {} if filename.endswith(".json") else []
    try:
        return json.loads(path.read_text())
    except Exception as e:
        logger.warning("Failed to load %s: %s", path, e)
        return {} if "semantic" in filename or "procedural" in filename else []


@router.get("/digest")
async def intelligence_digest(
    request: Request,
    camera_id: str = Query(..., description="Camera ID"),
):
    """Generate a scene intelligence digest — natural language briefing.

    Combines scene history, patterns, entities, weather into a 3-section briefing:
    1. Scene Profile (what kind of place this is)
    2. Last 30 Minutes (recent activity summary)
    3. Notable (anomalies or all-clear)
    """
    from api.routers.auth import get_tenant_camera_ids
    store = getattr(request.app.state, "event_store", None)
    if store:
        allowed = await get_tenant_camera_ids(request, store)
        if allowed is not None and camera_id not in allowed:
            raise HTTPException(403, "Access denied")

    import sqlite3, os
    db_path = _get_db_path()

    # Get camera name
    conn = sqlite3.connect(db_path)
    try:
        cam = conn.execute("SELECT name FROM cameras WHERE id=?", (camera_id,)).fetchone()
        cam_name = cam[0] if cam else camera_id
    finally:
        conn.close()

    from cortex.digest import generate_digest
    inference_url = os.environ.get("TRIO_INFERENCE_URL", "http://localhost:8000")
    digest = generate_digest(camera_id, cam_name, db_path, inference_url)

    return {
        "camera_id": camera_id,
        "camera_name": cam_name,
        "digest": digest or "Insufficient data for digest. Need at least 3 scene observations.",
    }


@router.get("/feed")
async def intelligence_feed(
    request: Request,
    hours: float = Query(24, description="Look-back window in hours"),
    limit: int = Query(20, ge=1, le=100),
):
    """Intelligence feed — structured insights from World Model + Synthesis.

    Returns actionable insights extracted from pipeline event metadata,
    sorted by severity. Each insight includes narrative, evidence frame,
    and confidence score.
    """
    from api.routers.auth import get_tenant_camera_ids
    store = getattr(request.app.state, "event_store", None)
    if not store or not store._db:
        return {"insights": [], "total": 0, "by_type": {}, "by_severity": {}}

    allowed_ids = await get_tenant_camera_ids(request, store)
    since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()

    try:
        cursor = await store._db.execute(
            """SELECT id, timestamp, camera_id, camera_name, description,
                      frame_path, metadata_json, alert_triggered
               FROM events
               WHERE timestamp >= ? AND metadata_json LIKE '%insight%'
               ORDER BY timestamp DESC
               LIMIT ?""",
            (since, limit * 3))
        rows = await cursor.fetchall()
    except Exception:
        return {"insights": [], "total": 0, "by_type": {}, "by_severity": {}}

    insights = []
    for row in rows:
        eid, ts, cam_id, cam_name, desc, frame, meta_str, alert = row

        if allowed_ids is not None and cam_id not in allowed_ids:
            continue

        try:
            meta = json.loads(meta_str) if meta_str else {}
        except Exception:
            continue

        for ins in meta.get("insights", []):
            insights.append({
                "id": f"{eid}_{ins.get('type', 'unknown')}",
                "event_id": eid,
                "timestamp": ts,
                "camera_id": cam_id,
                "camera_name": cam_name or cam_id,
                "type": ins.get("type", "unknown"),
                "severity": ins.get("severity", "info"),
                "narrative": ins.get("narrative", ""),
                "confidence": ins.get("confidence", 0),
                "frame_path": frame,
            })

        if len(insights) >= limit:
            break

    severity_rank = {"critical": 0, "high": 1, "medium": 2, "info": 3}
    insights.sort(key=lambda x: (severity_rank.get(x["severity"], 9), x["timestamp"]))
    insights = insights[:limit]

    by_type = Counter(i["type"] for i in insights)
    by_severity = Counter(i["severity"] for i in insights)

    return {
        "insights": insights,
        "total": len(insights),
        "by_type": dict(by_type),
        "by_severity": dict(by_severity),
        "period_hours": hours,
    }


@router.get("/scene-summary")
async def scene_summary(request: Request):
    """What Trio Knows — per-camera scene intelligence summary.

    Reads from database tables (scene_history, activity_patterns, tracked_entities).
    Falls back to JSON files if DB tables are empty.
    """
    from api.routers.auth import get_tenant_camera_ids
    store = getattr(request.app.state, "event_store", None)
    allowed_ids = None
    if store:
        allowed_ids = await get_tenant_camera_ids(request, store)

    # Read from DB
    import sqlite3
    conn = sqlite3.connect(_get_db_path())
    try:
        cam_rows = conn.execute("SELECT id, name FROM cameras WHERE enabled=1").fetchall()
    except Exception:
        conn.close()
        return {"cameras": []}

    cameras = []
    try:
      for cam_id, cam_name in cam_rows:
        if allowed_ids is not None and cam_id not in allowed_ids:
            continue

        # Scene history — latest + typical levels
        latest_scene = conn.execute(
            "SELECT scene_type, activity_level FROM scene_history WHERE camera_id=? ORDER BY id DESC LIMIT 1",
            (cam_id,)).fetchone()
        current_level = latest_scene[1] if latest_scene else ""
        scene_type = latest_scene[0] if latest_scene else ""

        # Most common scene type
        top_type = conn.execute(
            """SELECT scene_type, COUNT(*) as cnt FROM scene_history
               WHERE camera_id=? AND scene_type != '' GROUP BY scene_type ORDER BY cnt DESC LIMIT 1""",
            (cam_id,)).fetchone()
        if top_type:
            scene_type = top_type[0]

        # Typical activity levels per hour
        typical_levels = {}
        hour_rows = conn.execute(
            """SELECT hour, activity_level, COUNT(*) as cnt FROM scene_history
               WHERE camera_id=? AND activity_level != '' GROUP BY hour, activity_level ORDER BY hour, cnt DESC""",
            (cam_id,)).fetchall()
        for hour, level, cnt in hour_rows:
            if hour not in typical_levels:
                typical_levels[hour] = level  # most common level for this hour

        obs = conn.execute("SELECT COUNT(*) FROM scene_history WHERE camera_id=?", (cam_id,)).fetchone()[0]

        # Activity patterns — top 5 from DB
        pattern_rows = conn.execute(
            """SELECT activity, times_observed, typical_hours_json FROM activity_patterns
               WHERE camera_id=? ORDER BY times_observed DESC LIMIT 5""",
            (cam_id,)).fetchall()
        top_patterns = [{"activity": r[0], "count": r[1], "hours": json.loads(r[2] or "[]")} for r in pattern_rows]

        # Tracked entities — regulars from DB
        entity_rows = conn.execute(
            """SELECT display_name, entity_type, times_seen FROM tracked_entities
               WHERE camera_id=? AND is_regular=1 ORDER BY times_seen DESC LIMIT 10""",
            (cam_id,)).fetchall()
        regulars = [{"name": r[0], "type": r[1], "times_seen": r[2]} for r in entity_rows]

        # Entity counts
        total_entities = conn.execute("SELECT COUNT(*) FROM tracked_entities WHERE camera_id=?", (cam_id,)).fetchone()[0]
        regular_count = conn.execute("SELECT COUNT(*) FROM tracked_entities WHERE camera_id=? AND is_regular=1", (cam_id,)).fetchone()[0]
        vehicle_count = conn.execute("SELECT COUNT(*) FROM tracked_entities WHERE camera_id=? AND is_regular=1 AND entity_type='vehicle'", (cam_id,)).fetchone()[0]
        person_count = conn.execute("SELECT COUNT(*) FROM tracked_entities WHERE camera_id=? AND is_regular=1 AND entity_type='person'", (cam_id,)).fetchone()[0]

        # If DB is empty, fall back to JSON
        if obs == 0 and total_entities == 0:
            semantic = _load_json("semantic.json")
            cam_data = semantic.get(cam_id, {})
            if cam_data.get("total_observations", 0) > 0:
                obs = cam_data["total_observations"]
                scene_type = cam_data.get("learned_scene_type", "")
                # Load patterns from JSON
                json_patterns = cam_data.get("activity_patterns", [])
                top_patterns = [{"activity": p["activity"], "count": p.get("times_observed", 0),
                                 "hours": p.get("typical_hours", [])}
                                for p in sorted(json_patterns, key=lambda x: x.get("times_observed", 0), reverse=True)[:5]]

        # Build natural language summary
        summary_parts = []
        if scene_type:
            summary_parts.append(f"This is a {scene_type}.")
        if typical_levels:
            busy_hours = [str(h) for h, l in sorted(typical_levels.items()) if l == "busy"]
            quiet_hours = [str(h) for h, l in sorted(typical_levels.items()) if l == "quiet"]
            if busy_hours:
                summary_parts.append(f"Usually busy at {', '.join(f'{h}:00' for h in busy_hours[:3])}.")
            if quiet_hours:
                summary_parts.append(f"Quiet at {', '.join(f'{h}:00' for h in quiet_hours[:3])}.")
        if regulars:
            names = [r["name"] for r in regulars[:3]]
            summary_parts.append(f"Regulars: {', '.join(names)}.")
        if top_patterns:
            acts = [p["activity"] for p in top_patterns[:3]]
            summary_parts.append(f"Typical activity: {'; '.join(acts)}.")

        # Recent notable events (EVENT: descriptions, insights, anomalies)
        recent_events = conn.execute(
            """SELECT timestamp, description FROM events
               WHERE camera_id=? AND length(description) > 30
               AND (description LIKE 'EVENT:%' OR description LIKE '%arrived%' OR description LIKE '%departed%'
                    OR description LIKE '%delivery%' OR description LIKE '%unusual%' OR description LIKE '%No change%'
                    OR metadata_json LIKE '%insight%')
               ORDER BY timestamp DESC LIMIT 5""",
            (cam_id,)).fetchall()
        # Also get the latest VLM description regardless
        latest_desc = conn.execute(
            "SELECT timestamp, description FROM events WHERE camera_id=? AND length(description) > 50 ORDER BY timestamp DESC LIMIT 1",
            (cam_id,)).fetchone()

        notable_events = []
        for ts, desc in recent_events:
            # Clean up for display
            clean = desc.split("\n\n--- Intelligence ---")[0].strip()[:200]
            if clean and clean != "No change from normal state.":
                notable_events.append({
                    "timestamp": ts,
                    "time": ts[11:16] if len(ts) > 16 else ts,
                    "description": clean,
                })

        cameras.append({
            "camera_id": cam_id,
            "camera_name": cam_name or cam_id,
            "scene_type": scene_type,
            "observations": obs,
            "summary": " ".join(summary_parts),
            "current_activity_level": current_level,
            "typical_activity_levels": {str(k): v for k, v in typical_levels.items()},
            "regulars": regulars[:10],
            "top_patterns": [
                {"activity": p["activity"], "count": p.get("count", p.get("times_observed", 0)),
                 "hours": p.get("hours", p.get("typical_hours", []))}
                for p in top_patterns
            ],
            "entity_counts": {
                "total": total_entities,
                "regular": regular_count,
                "vehicles": vehicle_count,
                "persons": person_count,
            },
            "recent_events": notable_events[:5],
            "latest_description": latest_desc[1][:200] if latest_desc else "",
        })

    finally:
        conn.close()
    return {"cameras": cameras}


@router.get("/known-entities")
async def known_entities(
    request: Request,
    camera_id: str = Query(..., description="Camera ID"),
):
    """Known entities (vehicles, persons) from tracked_entities table."""
    from api.routers.auth import get_tenant_camera_ids
    store = getattr(request.app.state, "event_store", None)
    if store:
        allowed = await get_tenant_camera_ids(request, store)
        if allowed is not None and camera_id not in allowed:
            raise HTTPException(403, "Access denied")

    import sqlite3
    conn = sqlite3.connect(_get_db_path())
    try:
        vehicles = []
        persons = []
        rows = conn.execute(
            """SELECT display_name, entity_type, times_seen, is_regular, first_seen, last_seen
               FROM tracked_entities WHERE camera_id=? ORDER BY times_seen DESC""",
            (camera_id,)).fetchall()
        for r in rows:
            entry = {"description": r[0], "times_seen": r[2], "is_regular": bool(r[3]),
                     "first_seen": r[4], "last_seen": r[5]}
            if r[1] == "vehicle":
                vehicles.append(entry)
            else:
                persons.append(entry)
        obs = conn.execute("SELECT COUNT(*) FROM scene_history WHERE camera_id=?", (camera_id,)).fetchone()[0]
    finally:
        conn.close()

    return {
        "camera_id": camera_id,
        "vehicles": vehicles,
        "persons": persons,
        "total_observations": obs,
    }


@router.get("/activity-timeline")
async def activity_timeline(
    request: Request,
    camera_id: str = Query(..., description="Camera ID"),
    limit: int = Query(50, ge=1, le=200),
):
    """Recent scene snapshots from scene_history table."""
    from api.routers.auth import get_tenant_camera_ids
    store = getattr(request.app.state, "event_store", None)
    if store:
        allowed = await get_tenant_camera_ids(request, store)
        if allowed is not None and camera_id not in allowed:
            raise HTTPException(403, "Access denied")

    import sqlite3
    conn = sqlite3.connect(_get_db_path())
    try:
        rows = conn.execute(
            """SELECT timestamp, scene_type, activity_level, mood, people_count, vehicle_count,
                      activities_json, weather, local_time
               FROM scene_history WHERE camera_id=? ORDER BY id DESC LIMIT ?""",
            (camera_id, limit)).fetchall()
        events = [
            {"timestamp": r[0], "scene_type": r[1], "activity_level": r[2], "mood": r[3],
             "people_count": r[4], "vehicle_count": r[5],
             "activities": json.loads(r[6] or "[]"), "weather": r[7], "local_time": r[8]}
            for r in rows
        ]
        total = conn.execute("SELECT COUNT(*) FROM scene_history WHERE camera_id=?", (camera_id,)).fetchone()[0]
    finally:
        conn.close()

    return {
        "camera_id": camera_id,
        "events": events,
        "total": total,
    }


@router.get("/patterns")
async def detected_patterns(
    request: Request,
    camera_id: str = Query(..., description="Camera ID"),
):
    """Detected patterns from procedural memory.

    Returns learned routines, trends, and anomaly clusters.
    """
    from api.routers.auth import get_tenant_camera_ids
    store = getattr(request.app.state, "event_store", None)
    if store:
        allowed = await get_tenant_camera_ids(request, store)
        if allowed is not None and camera_id not in allowed:
            raise HTTPException(403, "Access denied")

    procedural = _load_json("procedural.json")

    # Hourly patterns
    hourly = _load_json("hourly_patterns.json")
    cam_hourly = hourly.get(camera_id, {})

    return {
        "camera_id": camera_id,
        "rules": procedural.get("rules", []),
        "hourly_patterns": cam_hourly,
    }


@router.get("/brief")
async def intelligence_brief(
    request: Request,
    camera_id: str = Query(..., description="Camera ID"),
):
    """Scene-specific intelligence brief — combines all memory layers.

    Returns a structured summary tailored to the scene type.
    """
    from api.routers.auth import get_tenant_camera_ids
    store = getattr(request.app.state, "event_store", None)
    if store:
        allowed = await get_tenant_camera_ids(request, store)
        if allowed is not None and camera_id not in allowed:
            raise HTTPException(403, "Access denied")

    semantic = _load_json("semantic.json")
    cam_data = semantic.get(camera_id, {})
    episodic = _load_json("episodic.json")
    cam_events = [e for e in episodic if e.get("camera_id") == camera_id]

    vehicles = cam_data.get("known_vehicles", [])
    persons = cam_data.get("known_persons", [])
    total_obs = cam_data.get("total_observations", 0)

    # Build intelligence brief
    regular_vehicles = [v for v in vehicles if v.get("is_regular")]
    unknown_vehicles = [v for v in vehicles if not v.get("is_regular")]
    regular_persons = [p for p in persons if p.get("is_regular")]

    # Severity distribution
    severity_counts = Counter(e.get("severity", "info") for e in cam_events)

    # Recent anomalies
    anomalies = [e for e in cam_events if e.get("severity") in ("high", "critical")]
    recent_anomalies = sorted(anomalies, key=lambda e: e.get("timestamp", ""), reverse=True)[:5]

    # Activity by hour (convert UTC to local time)
    hour_counts = Counter()
    for e in cam_events:
        ts = e.get("timestamp", "")
        try:
            dt = datetime.fromisoformat(ts)
            # Convert to local time if timezone-aware
            if dt.tzinfo is not None:
                dt = dt.astimezone()  # converts to system local timezone
            hour_counts[dt.hour] += 1
        except Exception:
            pass

    peak_hour = hour_counts.most_common(1)[0][0] if hour_counts else None

    return {
        "camera_id": camera_id,
        "camera_name": cam_data.get("camera_name", ""),
        "total_observations": total_obs,
        "summary": {
            "known_vehicles": len(vehicles),
            "regular_vehicles": len(regular_vehicles),
            "unknown_vehicles": len(unknown_vehicles),
            "known_persons": len(persons),
            "regular_visitors": len(regular_persons),
            "total_events": len(cam_events),
            "severity_distribution": dict(severity_counts),
            "peak_activity_hour": peak_hour,
        },
        "regular_vehicles": regular_vehicles,
        "unknown_vehicles": unknown_vehicles,
        "recent_anomalies": recent_anomalies,
        "quiet_hours": cam_data.get("quiet_hours", []),  # already in local time
    }


@router.get("/hourly-events")
async def hourly_events(request: Request):
    """Hourly event distribution for today — tenant-filtered."""
    from api.routers.auth import get_tenant_camera_ids
    store = getattr(request.app.state, "event_store", None)
    allowed_ids = None
    if store:
        allowed_ids = await get_tenant_camera_ids(request, store)

    import sqlite3
    conn = sqlite3.connect(_get_db_path())
    try:
        if allowed_ids:
            placeholders = ",".join("?" * len(allowed_ids))
            rows = conn.execute(f"""SELECT CAST(substr(timestamp, 12, 2) AS INTEGER) as hour, COUNT(*)
                FROM events WHERE timestamp >= date('now') AND camera_id IN ({placeholders})
                GROUP BY hour ORDER BY hour""", allowed_ids).fetchall()
        else:
            rows = conn.execute("""SELECT CAST(substr(timestamp, 12, 2) AS INTEGER) as hour, COUNT(*)
                FROM events WHERE timestamp >= date('now') GROUP BY hour ORDER BY hour""").fetchall()
    finally:
        conn.close()
    return {"hours": {h: c for h, c in rows}}
