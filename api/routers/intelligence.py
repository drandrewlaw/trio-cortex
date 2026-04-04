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

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from api.routers.auth import require_bearer_auth

logger = logging.getLogger("trio.intelligence")

router = APIRouter(
    prefix="/api/intelligence",
    tags=["intelligence"],
    dependencies=[Depends(require_bearer_auth)],
)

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
    local_offset_hours = round(
        (datetime.now().astimezone().utcoffset().total_seconds()) / 3600
    )
    return sorted(set((h + local_offset_hours) % 24 for h in utc_hours))


from cortex.pg import db_conn as _db_conn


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

    from cortex.digest import generate_digest

    # Get camera name
    with _db_conn() as conn:
        cam = conn.execute(
            "SELECT name FROM cameras WHERE id=?", (camera_id,)
        ).fetchone()
        cam_name = cam[0] if cam else camera_id

    digest = generate_digest(camera_id, cam_name)

    return {
        "camera_id": camera_id,
        "camera_name": cam_name,
        "digest": digest
        or "Insufficient data for digest. Need at least 3 scene observations.",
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
            (since, limit * 3),
        )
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
            insights.append(
                {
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
                }
            )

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

    Reads from database tables (observations, activity_patterns, tracked_entities).
    Falls back to JSON files if DB tables are empty.
    """
    from api.routers.auth import get_tenant_camera_ids, get_camera_filter

    store = getattr(request.app.state, "event_store", None)
    allowed_ids = None
    if store:
        allowed_ids = await get_tenant_camera_ids(request, store)
    else:
        # Fallback: filter by camera name keywords even without event_store
        cam_filter = get_camera_filter(request)
        if cam_filter is not None:
            with _db_conn() as _conn:
                all_cams = _conn.execute(
                    "SELECT id, name FROM cameras WHERE enabled=1"
                ).fetchall()
            allowed_ids = [
                c[0] for c in all_cams if any(kw in c[1].lower() for kw in cam_filter)
            ]

    # Read from DB
    import re as _re

    with _db_conn() as conn:
        try:
            cam_rows = conn.execute(
                "SELECT id, name FROM cameras WHERE enabled=1"
            ).fetchall()
        except Exception:
            return {"cameras": []}

        cameras = []
        for cam_id, cam_name in cam_rows:
            if allowed_ids is not None and cam_id not in allowed_ids:
                continue

            # Read from observations table (unified view)
            latest_obs = conn.execute(
                "SELECT scene_type, activity_level FROM observations WHERE camera_id=? ORDER BY timestamp DESC LIMIT 1",
                (cam_id,),
            ).fetchone()
            current_level = latest_obs[1] if latest_obs else ""
            scene_type = latest_obs[0] if latest_obs else ""

            # Most common scene type
            top_type = conn.execute(
                """SELECT scene_type, COUNT(*) as cnt FROM observations
                   WHERE camera_id=? AND scene_type != '' GROUP BY scene_type ORDER BY cnt DESC LIMIT 1""",
                (cam_id,),
            ).fetchone()
            if top_type:
                scene_type = top_type[0]

            # Typical activity levels per hour
            typical_levels = {}
            hour_rows = conn.execute(
                """SELECT hour, activity_level, COUNT(*) as cnt FROM observations
                   WHERE camera_id=? AND activity_level != '' GROUP BY hour, activity_level ORDER BY hour, cnt DESC""",
                (cam_id,),
            ).fetchall()
            for hour, level, cnt in hour_rows:
                if hour not in typical_levels:
                    typical_levels[hour] = level

            obs = conn.execute(
                "SELECT COUNT(*) FROM observations WHERE camera_id=?", (cam_id,)
            ).fetchone()[0]

            # Activity patterns — top 5 from DB
            pattern_rows = conn.execute(
                """SELECT activity, times_observed, typical_hours_json FROM activity_patterns
                   WHERE camera_id=? ORDER BY times_observed DESC LIMIT 5""",
                (cam_id,),
            ).fetchall()
            top_patterns = [
                {
                    "activity": r[0],
                    "count": r[1],
                    "hours": r[2]
                    if isinstance(r[2], list)
                    else json.loads(r[2] or "[]"),
                }
                for r in pattern_rows
            ]

            # Tracked entities — regulars from DB
            entity_rows = conn.execute(
                """SELECT display_name, entity_type, times_seen FROM tracked_entities
                   WHERE camera_id=? AND is_regular=1 ORDER BY times_seen DESC LIMIT 10""",
                (cam_id,),
            ).fetchall()
            regulars = [
                {"name": r[0], "type": r[1], "times_seen": r[2]} for r in entity_rows
            ]

            # Entity counts — single query instead of 4 separate ones
            count_row = conn.execute(
                """SELECT COUNT(*),
                          SUM(CASE WHEN is_regular=1 THEN 1 ELSE 0 END),
                          SUM(CASE WHEN is_regular=1 AND entity_type='vehicle' THEN 1 ELSE 0 END),
                          SUM(CASE WHEN is_regular=1 AND entity_type='person' THEN 1 ELSE 0 END)
                   FROM tracked_entities WHERE camera_id=?""",
                (cam_id,),
            ).fetchone()
            total_entities = count_row[0] or 0
            regular_count = int(count_row[1] or 0)
            vehicle_count = int(count_row[2] or 0)
            person_count = int(count_row[3] or 0)

            # If DB is empty, fall back to JSON
            if obs == 0 and total_entities == 0:
                semantic = _load_json("semantic.json")
                cam_data = semantic.get(cam_id, {})
                if cam_data.get("total_observations", 0) > 0:
                    obs = cam_data["total_observations"]
                    scene_type = cam_data.get("learned_scene_type", "")
                    json_patterns = cam_data.get("activity_patterns", [])
                    top_patterns = [
                        {
                            "activity": p["activity"],
                            "count": p.get("times_observed", 0),
                            "hours": p.get("typical_hours", []),
                        }
                        for p in sorted(
                            json_patterns,
                            key=lambda x: x.get("times_observed", 0),
                            reverse=True,
                        )[:5]
                    ]

            # Build natural language summary
            summary_parts = []
            if scene_type:
                summary_parts.append(f"This is a {scene_type}.")
            if typical_levels:
                busy_hours = [
                    str(h) for h, l in sorted(typical_levels.items()) if l == "busy"
                ]
                quiet_hours = [
                    str(h) for h, l in sorted(typical_levels.items()) if l == "quiet"
                ]
                if busy_hours:
                    summary_parts.append(
                        f"Usually busy at {', '.join(f'{h}:00' for h in busy_hours[:3])}."
                    )
                if quiet_hours:
                    summary_parts.append(
                        f"Quiet at {', '.join(f'{h}:00' for h in quiet_hours[:3])}."
                    )
            if regulars:
                names = [r["name"] for r in regulars[:3]]
                summary_parts.append(f"Regulars: {', '.join(names)}.")
            if top_patterns:
                acts = [p["activity"] for p in top_patterns[:3]]
                summary_parts.append(f"Typical activity: {'; '.join(acts)}.")

            # Recent notable events from observations
            recent_events = conn.execute(
                """SELECT timestamp, description FROM observations
                   WHERE camera_id=? AND length(description) > 30
                   AND (description LIKE 'EVENT:%' OR description LIKE '%arrived%' OR description LIKE '%departed%'
                        OR description LIKE '%delivery%' OR description LIKE '%unusual%'
                        OR description LIKE '%New vehicle%' OR description LIKE '%New person%'
                        OR description LIKE '%increased%' OR description LIKE '%decreased%')
                   ORDER BY timestamp DESC LIMIT 5""",
                (cam_id,),
            ).fetchall()
            # Latest description
            latest_desc = conn.execute(
                "SELECT timestamp, description FROM observations WHERE camera_id=? AND length(description) > 50 ORDER BY timestamp DESC LIMIT 1",
                (cam_id,),
            ).fetchone()

            notable_events = []
            for ts, desc in recent_events:
                clean = desc.split("\n\n--- Intelligence ---")[0].strip()
                clean = _re.sub(r"^EVENT:\s*", "", clean)
                clean = _re.sub(r"\s*\|\s*WHO:[^|]*\|", " — ", clean)
                clean = _re.sub(r"\s*\|\s*WHO:[^|]*$", "", clean)
                clean = _re.sub(r"\s*\|\s*DETAIL:\s*", ": ", clean)
                clean = _re.sub(r"\s*—\s*DETAIL:\s*", ": ", clean)
                clean = _re.sub(r"<\d+\.?\d*\s*se\w*>?", "", clean)
                clean = clean.strip()[:200]
                if clean and "No change from normal state" not in clean:
                    ts_str = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
                    notable_events.append(
                        {
                            "timestamp": ts_str,
                            "time": ts.strftime("%H:%M")
                            if hasattr(ts, "strftime")
                            else ts_str[11:16]
                            if len(ts_str) > 16
                            else ts_str,
                            "description": clean,
                        }
                    )

            cameras.append(
                {
                    "camera_id": cam_id,
                    "camera_name": cam_name or cam_id,
                    "scene_type": scene_type,
                    "observations": obs,
                    "summary": " ".join(summary_parts),
                    "current_activity_level": current_level,
                    "typical_activity_levels": {
                        str(k): v for k, v in typical_levels.items()
                    },
                    "regulars": regulars[:10],
                    "top_patterns": [
                        {
                            "activity": p["activity"],
                            "count": p.get("count", p.get("times_observed", 0)),
                            "hours": p.get("hours", p.get("typical_hours", [])),
                        }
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
                }
            )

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

    with _db_conn() as conn:
        vehicles = []
        persons = []
        rows = conn.execute(
            """SELECT display_name, entity_type, times_seen, is_regular, first_seen, last_seen
               FROM tracked_entities WHERE camera_id=? ORDER BY times_seen DESC""",
            (camera_id,),
        ).fetchall()
        for r in rows:
            entry = {
                "description": r[0],
                "times_seen": r[2],
                "is_regular": bool(r[3]),
                "first_seen": r[4],
                "last_seen": r[5],
            }
            if r[1] == "vehicle":
                vehicles.append(entry)
            else:
                persons.append(entry)
        obs = conn.execute(
            "SELECT COUNT(*) FROM observations WHERE camera_id=?", (camera_id,)
        ).fetchone()[0]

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
    """Recent observations timeline."""
    from api.routers.auth import get_tenant_camera_ids

    store = getattr(request.app.state, "event_store", None)
    if store:
        allowed = await get_tenant_camera_ids(request, store)
        if allowed is not None and camera_id not in allowed:
            raise HTTPException(403, "Access denied")

    with _db_conn() as conn:
        rows = conn.execute(
            """SELECT timestamp, scene_type, activity_level, people_count, vehicle_count,
                      context_json, severity
               FROM observations WHERE camera_id=? ORDER BY timestamp DESC LIMIT ?""",
            (camera_id, limit),
        ).fetchall()
        events = [
            {
                "timestamp": r[0],
                "scene_type": r[1],
                "activity_level": r[2],
                "people_count": r[3],
                "vehicle_count": r[4],
                "weather": json.loads(r[5] or "{}").get("weather", ""),
                "severity": r[6],
            }
            for r in rows
        ]
        total = conn.execute(
            "SELECT COUNT(*) FROM observations WHERE camera_id=?", (camera_id,)
        ).fetchone()[0]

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

    # Read from DB (observations + tracked_entities)
    with _db_conn() as conn:
        # Camera name
        cam_row = conn.execute(
            "SELECT name FROM cameras WHERE id=?", (camera_id,)
        ).fetchone()
        camera_name = cam_row[0] if cam_row else camera_id

        # Total observations
        total_obs = conn.execute(
            "SELECT COUNT(*) FROM observations WHERE camera_id=?", (camera_id,)
        ).fetchone()[0]

        # Entities from tracked_entities table
        entity_rows = conn.execute(
            """SELECT display_name, entity_type, times_seen, is_regular, first_seen, last_seen
               FROM tracked_entities WHERE camera_id=? ORDER BY times_seen DESC""",
            (camera_id,),
        ).fetchall()

        vehicles = [
            {
                "description": r[0],
                "type": r[1],
                "times_seen": r[2],
                "is_regular": bool(r[3]),
                "first_seen": r[4],
                "last_seen": r[5],
            }
            for r in entity_rows
            if r[1] == "vehicle"
        ]
        persons = [
            {
                "description": r[0],
                "type": r[1],
                "times_seen": r[2],
                "is_regular": bool(r[3]),
                "first_seen": r[4],
                "last_seen": r[5],
            }
            for r in entity_rows
            if r[1] == "person"
        ]

        regular_vehicles = [v for v in vehicles if v["is_regular"]]
        unknown_vehicles = [v for v in vehicles if not v["is_regular"]]
        regular_persons = [p for p in persons if p["is_regular"]]

        # Severity distribution from observations
        sev_rows = conn.execute(
            "SELECT severity, COUNT(*) FROM observations WHERE camera_id=? GROUP BY severity",
            (camera_id,),
        ).fetchall()
        severity_counts = {r[0]: r[1] for r in sev_rows}

        # Recent anomalies
        anom_rows = conn.execute(
            """SELECT timestamp, description, severity FROM observations
               WHERE camera_id=? AND severity IN ('high','critical')
               ORDER BY timestamp DESC LIMIT 5""",
            (camera_id,),
        ).fetchall()
        recent_anomalies = [
            {"timestamp": r[0], "description": r[1][:200], "severity": r[2]}
            for r in anom_rows
        ]

        # Peak hour
        peak_row = conn.execute(
            "SELECT hour, COUNT(*) as c FROM observations WHERE camera_id=? GROUP BY hour ORDER BY c DESC LIMIT 1",
            (camera_id,),
        ).fetchone()
        peak_hour = peak_row[0] if peak_row else None

    return {
        "camera_id": camera_id,
        "camera_name": camera_name,
        "total_observations": total_obs,
        "summary": {
            "known_vehicles": len(vehicles),
            "regular_vehicles": len(regular_vehicles),
            "unknown_vehicles": len(unknown_vehicles),
            "known_persons": len(persons),
            "regular_visitors": len(regular_persons),
            "total_events": total_obs,
            "severity_distribution": severity_counts,
            "peak_activity_hour": peak_hour,
        },
        "regular_vehicles": regular_vehicles,
        "unknown_vehicles": unknown_vehicles,
        "recent_anomalies": recent_anomalies,
        "quiet_hours": [],
    }


@router.get("/hourly-events")
async def hourly_events(request: Request):
    """Hourly event distribution for today — tenant-filtered."""
    from api.routers.auth import get_tenant_camera_ids

    store = getattr(request.app.state, "event_store", None)
    allowed_ids = None
    if store:
        allowed_ids = await get_tenant_camera_ids(request, store)

    with _db_conn() as conn:
        if allowed_ids is None:
            rows = conn.execute("""SELECT hour, COUNT(*)
                FROM observations WHERE timestamp >= date('now') GROUP BY hour ORDER BY hour""").fetchall()
        elif not allowed_ids:
            rows = []
        else:
            placeholders = ",".join("?" * len(allowed_ids))
            rows = conn.execute(
                f"""SELECT hour, COUNT(*)
                FROM observations WHERE timestamp >= date('now') AND camera_id IN ({placeholders})
                GROUP BY hour ORDER BY hour""",
                allowed_ids,
            ).fetchall()

    return {"hours": {h: c for h, c in rows}}
