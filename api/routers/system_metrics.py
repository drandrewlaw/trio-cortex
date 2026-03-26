"""System Metrics API — pipeline health across all 4 cognitive layers.

Two endpoints:
  /api/system/metrics       — tenant-filtered (user sees only their pipelines)
  /api/system/admin/metrics — all pipelines (admin/status page, no auth)
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Request

logger = logging.getLogger("trio.system_metrics")

router = APIRouter(prefix="/api/system", tags=["system"])

MEMORY_STORE = Path(__file__).resolve().parent.parent.parent / "memory_store"
DB_PATH = os.environ.get("TRIO_DB_PATH",
    str(Path(__file__).resolve().parent.parent.parent.parent / "trio-core" / "data" / "trio_console.db"))

# Expected baseline slots per camera: 24 hours * 7 days = 168
EXPECTED_BASELINE_SLOTS = 168


def _get_store(request: Request):
    return getattr(request.app.state, "event_store", None)


async def _build_metrics(store, cameras: list[dict]) -> dict:
    """Build metrics for a list of cameras."""
    # Load semantic memory
    semantic = {}
    semantic_path = MEMORY_STORE / "semantic.json"
    if semantic_path.exists():
        try:
            semantic = json.loads(semantic_path.read_text())
        except Exception:
            pass

    # Load episodic counts
    episodic_counts = Counter()
    episodic_path = MEMORY_STORE / "episodic.json"
    if episodic_path.exists():
        try:
            episodes = json.loads(episodic_path.read_text())
            episodic_counts = Counter(e.get("camera_id") for e in episodes)
        except Exception:
            pass

    # Query DB
    recent_events = {}
    baselines_info = {}
    patterns_info = {}
    if store and store._db:
        try:
            since = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
            cursor = await store._db.execute(
                "SELECT camera_id, COUNT(*) FROM events WHERE timestamp >= ? GROUP BY camera_id",
                (since,))
            recent_events = {r[0]: r[1] for r in await cursor.fetchall()}

            cursor = await store._db.execute(
                "SELECT camera_id, COUNT(*), SUM(CASE WHEN n_samples >= 10 THEN 1 ELSE 0 END) FROM baselines GROUP BY camera_id")
            baselines_info = {r[0]: {"slots": r[1], "sufficient": r[2] or 0}
                              for r in await cursor.fetchall()}
        except Exception:
            pass

        # Check for patterns table
        try:
            cursor = await store._db.execute(
                "SELECT camera_id, COUNT(*) FROM patterns GROUP BY camera_id")
            patterns_info = {r[0]: r[1] for r in await cursor.fetchall()}
        except Exception:
            pass

    # Build per-camera metrics
    pipeline_metrics = []
    for cam in cameras:
        cam_id = cam["id"]
        sem = semantic.get(cam_id, {})
        bl = baselines_info.get(cam_id, {})
        events_24h = recent_events.get(cam_id, 0)

        vehicles = len(sem.get("known_vehicles", []))
        regular = sum(1 for v in sem.get("known_vehicles", []) if v.get("is_regular"))
        persons = len(sem.get("known_persons", []))
        entities_learned = vehicles + persons

        # Baseline coverage: slots with >=10 samples / expected slots
        sufficient_slots = bl.get("sufficient", 0)
        coverage_pct = round(sufficient_slots / EXPECTED_BASELINE_SLOTS * 100) if EXPECTED_BASELINE_SLOTS else 0

        # Synthesis status
        if bl.get("slots", 0) == 0 and events_24h == 0:
            synth_status = "offline"
        elif coverage_pct >= 10:
            synth_status = "ready"
        else:
            synth_status = "learning"

        pipeline_metrics.append({
            "camera_id": cam_id,
            "camera_name": cam["name"],
            "perception": {
                "status": "active" if events_24h > 0 else "idle",
                "frames_24h": events_24h,  # events count as proxy for frames
                "motion_rate": "\u2014",    # not available from DB
            },
            "extraction": {
                "vlm_calls_24h": events_24h,  # each event = 1 VLM call
                "avg_latency": "\u2014",       # not available from DB
            },
            "memory": {
                "entities_learned": entities_learned,
                "vehicles": vehicles,
                "regular": regular,
                "persons": persons,
                "status": "active" if entities_learned > 0 else "no data",
            },
            "synthesis": {
                "status": synth_status,
                "baseline_coverage": f"{coverage_pct}%",
                "insights_today": 0,  # no insights table yet
                "patterns": patterns_info.get(cam_id, 0),
            },
        })

    # System metrics
    try:
        ps = subprocess.check_output(["pgrep", "-f", "pipeline_unified"], timeout=5).decode().strip()
        running = len(ps.split("\n")) if ps else 0
    except Exception:
        running = 0

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "system": {
            "pipelines_running": running,
            "pipelines_total": len(cameras),
            "total_events": sum(recent_events.get(c["id"], 0) for c in cameras),
        },
        "pipelines": pipeline_metrics,
    }


@router.get("/metrics")
async def system_metrics(request: Request):
    """Tenant-filtered — user only sees their own pipelines."""
    store = _get_store(request)
    if not store:
        return {"pipelines": [], "system": {}}

    from api.routers.auth import get_camera_filter
    all_cameras = await store.list_cameras()
    camera_filter = get_camera_filter(request)
    if camera_filter:
        cameras = [c for c in all_cameras if any(kw in c["name"].lower() for kw in camera_filter)]
    else:
        cameras = all_cameras

    return await _build_metrics(store, cameras)


@router.get("/admin/metrics")
async def admin_metrics(request: Request):
    """Admin view — ALL pipelines, no tenant filter. For public /status page."""
    store = _get_store(request)
    if not store:
        return {"pipelines": [], "system": {}}

    cameras = await store.list_cameras()
    return await _build_metrics(store, cameras)
