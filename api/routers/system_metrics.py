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
    if store and store._db:
        try:
            since = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
            cursor = await store._db.execute(
                "SELECT camera_id, COUNT(*) FROM events WHERE timestamp >= ? GROUP BY camera_id",
                (since,))
            recent_events = {r[0]: r[1] for r in await cursor.fetchall()}

            cursor = await store._db.execute(
                "SELECT camera_id, COUNT(*), AVG(n_samples) FROM baselines GROUP BY camera_id")
            baselines_info = {r[0]: {"slots": r[1], "avg_samples": round(r[2] or 0)}
                              for r in await cursor.fetchall()}
        except Exception:
            pass

    # Build per-camera metrics
    cam_ids = {c["id"] for c in cameras}
    pipeline_metrics = []
    for cam in cameras:
        cam_id = cam["id"]
        sem = semantic.get(cam_id, {})
        bl = baselines_info.get(cam_id, {})

        pipeline_metrics.append({
            "camera_id": cam_id,
            "camera_name": cam["name"],
            "perception": {
                "status": "active" if recent_events.get(cam_id, 0) > 0 else "idle",
                "events_24h": recent_events.get(cam_id, 0),
            },
            "extraction": {
                "total_events": recent_events.get(cam_id, 0),
            },
            "memory": {
                "observations": sem.get("total_observations", 0),
                "vehicles": len(sem.get("known_vehicles", [])),
                "regular_vehicles": sum(1 for v in sem.get("known_vehicles", []) if v.get("is_regular")),
                "persons": len(sem.get("known_persons", [])),
                "episodes": episodic_counts.get(cam_id, 0),
                "status": "active" if sem.get("total_observations", 0) > 0 else "no data",
            },
            "synthesis": {
                "baseline_slots": bl.get("slots", 0),
                "avg_samples": bl.get("avg_samples", 0),
                "status": "learning" if bl.get("avg_samples", 0) < 10 else "ready",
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
