"""System Metrics API — real-time pipeline health across all 4 layers.

Provides a single endpoint that shows the health of every pipeline
across Perception → Extraction → Memory → Synthesis.

This is the "is the system working?" dashboard data.
"""

from __future__ import annotations

import json
import logging
import os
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


@router.get("/metrics")
async def system_metrics(request: Request):
    """Full system health across all 4 layers for every camera.

    Returns a table-like structure that the frontend can render
    as a pipeline health dashboard.
    """
    store = _get_store(request)

    # Get all cameras
    cameras = []
    if store:
        cameras = await store.list_cameras()

    # Load semantic memory
    semantic = {}
    semantic_path = MEMORY_STORE / "semantic.json"
    if semantic_path.exists():
        try:
            semantic = json.loads(semantic_path.read_text())
        except Exception:
            pass

    # Load episodic memory
    episodic_counts = Counter()
    episodic_path = MEMORY_STORE / "episodic.json"
    if episodic_path.exists():
        try:
            episodes = json.loads(episodic_path.read_text())
            episodic_counts = Counter(e.get("camera_id") for e in episodes)
        except Exception:
            pass

    # Query DB for recent events per camera
    recent_events = {}
    recent_insights = {}
    if store and store._db:
        try:
            since = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
            cursor = await store._db.execute(
                "SELECT camera_id, COUNT(*) FROM events WHERE timestamp >= ? GROUP BY camera_id",
                (since,))
            recent_events = {r[0]: r[1] for r in await cursor.fetchall()}

            # Check baselines
            cursor = await store._db.execute(
                "SELECT camera_id, COUNT(*), AVG(n_samples) FROM baselines GROUP BY camera_id")
            baselines_info = {r[0]: {"slots": r[1], "avg_samples": round(r[2] or 0)}
                              for r in await cursor.fetchall()}
        except Exception:
            baselines_info = {}
    else:
        baselines_info = {}

    # Build per-camera metrics
    pipeline_metrics = []
    for cam in cameras:
        cam_id = cam["id"]
        cam_name = cam["name"]

        # Memory layer
        sem = semantic.get(cam_id, {})
        vehicles = len(sem.get("known_vehicles", []))
        regular = sum(1 for v in sem.get("known_vehicles", []) if v.get("is_regular"))
        persons = len(sem.get("known_persons", []))
        observations = sem.get("total_observations", 0)
        episodes = episodic_counts.get(cam_id, 0)

        # Synthesis layer
        bl = baselines_info.get(cam_id, {})

        pipeline_metrics.append({
            "camera_id": cam_id,
            "camera_name": cam_name,
            "perception": {
                "status": "active" if recent_events.get(cam_id, 0) > 0 else "idle",
                "events_24h": recent_events.get(cam_id, 0),
            },
            "extraction": {
                "total_events": recent_events.get(cam_id, 0),
            },
            "memory": {
                "observations": observations,
                "vehicles": vehicles,
                "regular_vehicles": regular,
                "persons": persons,
                "episodes": episodes,
                "status": "active" if observations > 0 else "no data",
            },
            "synthesis": {
                "baseline_slots": bl.get("slots", 0),
                "avg_samples": bl.get("avg_samples", 0),
                "status": "learning" if bl.get("avg_samples", 0) < 10 else "ready",
            },
        })

    # System-level metrics
    import subprocess
    try:
        mem_info = subprocess.check_output(
            ["python3", "-c", "import psutil; m=psutil.virtual_memory(); print(f'{m.used//1024//1024},{m.available//1024//1024},{m.percent}')"],
            timeout=5).decode().strip().split(",")
        system_mem = {"used_mb": int(mem_info[0]), "free_mb": int(mem_info[1]), "percent": float(mem_info[2])}
    except Exception:
        system_mem = {"used_mb": 0, "free_mb": 0, "percent": 0}

    # Count running pipelines (check process list)
    try:
        ps = subprocess.check_output(["pgrep", "-f", "pipeline_unified"], timeout=5).decode().strip()
        running_pipelines = len(ps.split("\n")) if ps else 0
    except Exception:
        running_pipelines = 0

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "system": {
            "pipelines_running": running_pipelines,
            "pipelines_total": len(cameras),
            "memory": system_mem,
            "total_events": sum(recent_events.values()),
        },
        "pipelines": pipeline_metrics,
    }
