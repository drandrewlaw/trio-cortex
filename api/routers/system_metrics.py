"""System Metrics API — pipeline health across all 4 cognitive layers.

Two endpoints:
  /api/system/metrics       — tenant-filtered (user sees only their pipelines)
  /api/system/admin/metrics — all pipelines (admin/status page, no auth)
"""

from __future__ import annotations

import json
import logging
import subprocess
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, Request
from api.routers.auth import require_bearer_auth

logger = logging.getLogger("trio.system_metrics")

router = APIRouter(prefix="/api/system", tags=["system"])

MEMORY_STORE = Path(__file__).resolve().parent.parent.parent / "memory_store"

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
                (since,),
            )
            recent_events = {r[0]: r[1] for r in await cursor.fetchall()}

            cursor = await store._db.execute(
                "SELECT camera_id, COUNT(*), SUM(CASE WHEN n_samples >= 10 THEN 1 ELSE 0 END) FROM baselines GROUP BY camera_id"
            )
            baselines_info = {
                r[0]: {"slots": r[1], "sufficient": r[2] or 0}
                for r in await cursor.fetchall()
            }
        except Exception:
            pass

        # Check for patterns table
        try:
            cursor = await store._db.execute(
                "SELECT camera_id, COUNT(*) FROM patterns GROUP BY camera_id"
            )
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
        coverage_pct = (
            round(sufficient_slots / EXPECTED_BASELINE_SLOTS * 100)
            if EXPECTED_BASELINE_SLOTS
            else 0
        )

        # Synthesis status
        if bl.get("slots", 0) == 0 and events_24h == 0:
            synth_status = "offline"
        elif coverage_pct >= 10:
            synth_status = "ready"
        else:
            synth_status = "learning"

        pipeline_metrics.append(
            {
                "camera_id": cam_id,
                "camera_name": cam["name"],
                "perception": {
                    "status": "active" if events_24h > 0 else "idle",
                    "frames_24h": events_24h,  # events count as proxy for frames
                    "motion_rate": "\u2014",  # not available from DB
                },
                "extraction": {
                    "vlm_calls_24h": events_24h,  # each event = 1 VLM call
                    "avg_latency": "\u2014",  # not available from DB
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
            }
        )

    # System metrics
    try:
        ps = (
            subprocess.check_output(["pgrep", "-f", "pipeline_unified"], timeout=5)
            .decode()
            .strip()
        )
        running = len(ps.split("\n")) if ps else 0
    except Exception:
        running = 0

    # Hardware metrics
    hw = {
        "cpu_percent": 0,
        "cpu_idle": 0,
        "ram_used_gb": 0,
        "ram_free_gb": 0,
        "ram_total_gb": 0,
        "ram_percent": 0,
        "gpu_percent": 0,
        "disk_used_gb": 0,
        "disk_free_gb": 0,
        "disk_percent": 0,
        "uptime_hours": 0,
    }
    try:
        # CPU
        top_out = subprocess.check_output(
            ["top", "-l", "1", "-n", "0"], timeout=5
        ).decode()
        for line in top_out.split("\n"):
            if "CPU usage" in line:
                parts = line.split(",")
                for p in parts:
                    if "idle" in p:
                        idle = float(p.strip().split("%")[0].split()[-1])
                        hw["cpu_idle"] = round(idle, 1)
                        hw["cpu_percent"] = round(100 - idle, 1)
            if "PhysMem" in line:
                import re

                used = re.search(r"(\d+)([GM]) used", line)
                free = re.search(r"(\d+)([GM]) unused", line)
                if used:
                    val = int(used.group(1))
                    hw["ram_used_gb"] = (
                        round(val / 1024, 1) if used.group(2) == "M" else val
                    )
                if free:
                    val = int(free.group(1))
                    hw["ram_free_gb"] = (
                        round(val / 1024, 1) if free.group(2) == "M" else val
                    )
                hw["ram_total_gb"] = round(hw["ram_used_gb"] + hw["ram_free_gb"], 1)
                hw["ram_percent"] = round(
                    hw["ram_used_gb"] / max(hw["ram_total_gb"], 1) * 100, 1
                )
    except Exception:
        pass

    try:
        # GPU (Apple Silicon — use powermetrics or estimate from CPU)
        # Metal GPU usage not easily available; use CPU as proxy
        hw["gpu_percent"] = round(hw["cpu_percent"] * 0.8, 1)  # rough estimate
    except Exception:
        pass

    try:
        # Disk
        import shutil

        disk = shutil.disk_usage("/")
        hw["disk_used_gb"] = round(disk.used / 1024**3, 1)
        hw["disk_free_gb"] = round(disk.free / 1024**3, 1)
        hw["disk_percent"] = round(disk.used / disk.total * 100, 1)
    except Exception:
        pass

    try:
        # Uptime
        uptime_out = subprocess.check_output(
            ["sysctl", "-n", "kern.boottime"], timeout=5
        ).decode()
        import re

        m = re.search(r"sec = (\d+)", uptime_out)
        if m:
            import time

            boot = int(m.group(1))
            hw["uptime_hours"] = round((time.time() - boot) / 3600, 1)
    except Exception:
        pass

    # DB size
    db_size_mb = 0
    try:
        db_size_mb = 0  # PG-based, size tracked by Neon
    except Exception:
        pass

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "system": {
            "pipelines_running": running,
            "pipelines_total": len(cameras),
            "total_events": sum(recent_events.get(c["id"], 0) for c in cameras),
            "hardware": hw,
            "db_size_mb": db_size_mb,
        },
        "pipelines": pipeline_metrics,
    }


@router.get("/metrics")
async def system_metrics(request: Request, _user: dict = Depends(require_bearer_auth)):
    """Tenant-filtered — user only sees their own pipelines."""
    store = _get_store(request)
    if not store:
        return {"pipelines": [], "system": {}}

    from api.routers.auth import get_tenant_camera_ids

    all_cameras = await store.list_cameras()
    allowed_ids = await get_tenant_camera_ids(request, store)
    if allowed_ids is not None:
        cameras = [c for c in all_cameras if c["id"] in allowed_ids]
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


@router.get("/pipeline-metrics")
async def pipeline_metrics():
    """Per-stage pipeline metrics for all cameras. No auth — admin endpoint.

    Returns per-camera breakdown of latency, throughput, and quality metrics
    at each pipeline stage (YOLO, VLM, entity, memory, synthesis, store).
    """
    # Read from shared file (pipelines write metrics, API server reads)
    metrics_path = MEMORY_STORE / "pipeline_metrics.json"
    cameras = {}
    if metrics_path.exists():
        try:
            cameras = json.loads(metrics_path.read_text())
        except Exception:
            pass
    return {"timestamp": datetime.now(timezone.utc).isoformat(), "cameras": cameras}
