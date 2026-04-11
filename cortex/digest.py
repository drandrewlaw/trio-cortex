"""Scene Intelligence Digest — periodic synthesis of accumulated observations.

Instead of per-event z-score alerts, produces a holistic narrative summary
every N minutes by combining:
- Recent scene history (what's been happening)
- Activity patterns (what's typical)
- Entity knowledge (who/what is regular)
- External context (weather, time)
- Recent anomalies (what stood out)

The digest answers: "What's the story of this scene right now?"
"""

from __future__ import annotations

import json
import logging

from cortex.pg import db_conn

logger = logging.getLogger("cortex.digest")


def generate_digest_prompt(
    camera_id: str, camera_name: str, db_path: str = ""
) -> str | None:
    """Build a prompt for the VLM to generate a scene intelligence digest.

    Returns None if insufficient data for a meaningful digest.
    db_path is ignored (kept for backward compat) — reads from PG.
    """
    with db_conn() as conn:
        scenes = conn.execute(
            """SELECT scene_type, activity_level, people_count, vehicle_count,
            context_json
            FROM observations WHERE camera_id=? ORDER BY timestamp DESC LIMIT 10""",
            (camera_id,),
        ).fetchall()

        if len(scenes) < 3:
            logger.warning("Digest: only %d scenes for %s", len(scenes), camera_id)
            return None

        levels = conn.execute(
            """SELECT hour, activity_level, COUNT(*) as cnt FROM observations
            WHERE camera_id=? AND activity_level != '' GROUP BY hour, activity_level
            ORDER BY hour, cnt DESC""",
            (camera_id,),
        ).fetchall()
        patterns = conn.execute(
            """SELECT activity, times_observed FROM activity_patterns
            WHERE camera_id=? ORDER BY times_observed DESC LIMIT 5""",
            (camera_id,),
        ).fetchall()
        regulars = conn.execute(
            """SELECT display_name, entity_type, times_seen FROM tracked_entities
            WHERE camera_id=? AND is_regular=1 ORDER BY times_seen DESC LIMIT 8""",
            (camera_id,),
        ).fetchall()
        latest = conn.execute(
            """SELECT description FROM observations
            WHERE camera_id=? AND length(description) > 50
            ORDER BY timestamp DESC LIMIT 1""",
            (camera_id,),
        ).fetchone()
        insights = conn.execute(
            """SELECT description, severity FROM observations
            WHERE camera_id=? AND severity IN ('high', 'critical')
            ORDER BY timestamp DESC LIMIT 3""",
            (camera_id,),
        ).fetchall()
        total_events = conn.execute(
            "SELECT COUNT(*) FROM observations WHERE camera_id=?", (camera_id,)
        ).fetchone()[0]

    typical = {}
    for hour, level, cnt in levels:
        if hour not in typical:
            typical[hour] = level
    total_snapshots = total_events

    # Build context for LLM
    current = scenes[0]
    scene_type = current[0] or "unknown"
    activity = current[1] or "unknown"
    raw_ctx = current[4]
    ctx = (
        raw_ctx
        if isinstance(raw_ctx, dict)
        else json.loads(raw_ctx or "{}")
        if raw_ctx
        else {}
    )
    weather = ctx.get("weather", "")
    local_time = ctx.get("local_time", "")

    # People/vehicle trend (last 10 snapshots)
    people_trend = [s[2] for s in reversed(scenes)]
    vehicle_trend = [s[3] for s in reversed(scenes)]

    # Format patterns
    pattern_str = (
        ", ".join(f"{p[0]} ({p[1]}x)" for p in patterns)
        if patterns
        else "none learned yet"
    )

    # Format regulars
    regular_str = (
        ", ".join(f"{r[0]} ({r[1]}, seen {r[2]}x)" for r in regulars)
        if regulars
        else "none identified yet"
    )

    # Format recent notable observations
    insight_strs = []
    for row in insights:
        desc_short = (row[0] or "")[:150].replace("EVENT: ", "")
        insight_strs.append(f"[{row[1]}] {desc_short}")

    # Format typical hours
    typical_str = (
        ", ".join(f"{h}:00={l}" for h, l in sorted(typical.items()))
        if typical
        else "not enough data"
    )

    # Current scene description
    current_desc = latest[0][:300] if latest else "no description available"

    prompt = f"""You are a scene intelligence analyst. Write a 3-section briefing for this camera location.

=== CONTEXT ===
LOCATION: {camera_name}
SCENE TYPE: {scene_type}
LOCAL TIME: {local_time}
WEATHER: {weather or "unknown"}
TOTAL LEARNING: {total_snapshots} observations from {total_events} events

CURRENT SCENE: {current_desc}

RECENT TREND (last 10 observations):
- People count: {people_trend}
- Vehicle count: {vehicle_trend}
- Current activity: {activity}

TYPICAL FOR THIS LOCATION:
- Hourly patterns: {typical_str}
- Common activities: {pattern_str}
- Regulars: {regular_str}

RECENT ANOMALIES:
{chr(10).join(insight_strs) if insight_strs else "None."}

=== YOUR BRIEFING (write exactly 3 sections) ===

SCENE PROFILE: (1 sentence — what kind of place this is, based on all observations)

LAST 30 MINUTES: (2-3 sentences — what's been happening, people/vehicle flow, activity level, weather impact if any)

NOTABLE: (1-2 sentences — anything unusual, anomalous, or worth calling out. If nothing unusual, say "All normal — scene is consistent with typical patterns for this time.")

Rules:
- Be specific with numbers and times
- Compare current to typical ("busier than usual", "quieter than expected")
- If weather data available, note its potential impact
- Do NOT use technical jargon (no z-scores, baselines, thresholds)
- Write for a human analyst, not an engineer"""

    return prompt


def generate_digest(camera_id: str, camera_name: str, db_path: str = "") -> str | None:
    """Generate a scene intelligence digest.

    First tries VLM for natural language generation.
    Falls back to template-based digest if VLM is unavailable.
    db_path is ignored — reads from PG.
    """
    with db_conn() as conn:
        scenes = conn.execute(
            """SELECT scene_type, activity_level, people_count, vehicle_count,
            context_json FROM observations WHERE camera_id=? ORDER BY timestamp DESC LIMIT 10""",
            (camera_id,),
        ).fetchall()

        if len(scenes) < 3:
            return None

        latest = conn.execute(
            """SELECT description FROM observations
            WHERE camera_id=? AND length(description) > 50
            ORDER BY timestamp DESC LIMIT 1""",
            (camera_id,),
        ).fetchone()

        patterns = conn.execute(
            """SELECT activity, times_observed FROM activity_patterns
            WHERE camera_id=? ORDER BY times_observed DESC LIMIT 3""",
            (camera_id,),
        ).fetchall()

        regulars = conn.execute(
            """SELECT display_name, times_seen FROM tracked_entities
            WHERE camera_id=? AND is_regular=1 ORDER BY times_seen DESC LIMIT 3""",
            (camera_id,),
        ).fetchall()

        insight_rows = conn.execute(
            """SELECT description, severity FROM observations
            WHERE camera_id=? AND severity IN ('high', 'critical')
            ORDER BY timestamp DESC LIMIT 2""",
            (camera_id,),
        ).fetchall()

        top_type = conn.execute(
            """SELECT scene_type, COUNT(*) as cnt FROM observations
            WHERE camera_id=? AND scene_type != '' GROUP BY scene_type ORDER BY cnt DESC LIMIT 1""",
            (camera_id,),
        ).fetchone()

        total_obs = conn.execute(
            "SELECT COUNT(*) FROM observations WHERE camera_id=?", (camera_id,)
        ).fetchone()[0]

    # Build template-based digest
    current = scenes[0]
    scene_type = top_type[0] if top_type else (current[0] or "scene")
    activity = current[1] or "moderate"
    # Extract weather/local_time from context_json
    raw_ctx = current[4]
    ctx = (
        raw_ctx
        if isinstance(raw_ctx, dict)
        else json.loads(raw_ctx or "{}")
        if raw_ctx
        else {}
    )
    weather = ctx.get("weather", "")
    local_time = ctx.get("local_time", "")

    # People/vehicle averages
    people_avg = sum(s[2] for s in scenes) / len(scenes)
    vehicle_avg = sum(s[3] for s in scenes) / len(scenes)

    # Scene profile
    parts = [f"SCENE PROFILE: {camera_name} is a {scene_type}"]
    if total_obs > 50:
        parts[-1] += f", observed {total_obs} times."
    else:
        parts[-1] += "."

    # Last 30 minutes
    last30 = f"LAST 30 MINUTES: Currently {activity}."
    if people_avg > 0.5:
        last30 += f" Averaging {people_avg:.0f} people"
    if vehicle_avg > 0.5:
        last30 += f" and {vehicle_avg:.0f} vehicles per observation."
    else:
        last30 += "."
    if weather:
        last30 += f" Weather: {weather}."
    if local_time:
        last30 += f" Local time: {local_time}."
    if patterns:
        top_acts = [p[0] for p in patterns[:2]]
        last30 += f" Primary activity: {', '.join(top_acts)}."
    if regulars:
        names = [r[0] for r in regulars[:2]]
        last30 += f" Known regulars present: {', '.join(names)}."
    parts.append(last30)

    # Notable
    notable_items = []
    for row in insight_rows:
        desc_short = (row[0] or "")[:150].replace("EVENT: ", "")
        if desc_short:
            notable_items.append(desc_short)

    if notable_items:
        parts.append(f"NOTABLE: {notable_items[0]}")
    else:
        parts.append(
            "NOTABLE: All normal — scene is consistent with typical patterns for this time."
        )

    template_digest = "\n\n".join(parts)

    try:
        from cortex.vlm_client import describe_frame
        import base64
        import numpy as np
        import cv2

        dummy = np.zeros((32, 32, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", dummy)
        dummy_b64 = base64.b64encode(buf.tobytes()).decode()
        prompt = generate_digest_prompt(camera_id, camera_name, db_path)
        if prompt:
            result = describe_frame(dummy_b64, prompt)
            text = result.get("text", "").strip()
            if len(text) > 50 and not text.startswith("ERROR"):
                return text
    except Exception:
        pass

    return template_digest
