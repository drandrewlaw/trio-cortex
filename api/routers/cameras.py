"""Cameras API router for Trio Console."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import tempfile
import time

import cv2
import numpy as np

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from api.routers.auth import require_auth
from api.store import CameraSnapshotRecord
from cortex.stream.exceptions import FrameCaptureError
from cortex.stream.types import SessionState

from api.console_models import CameraIn, CameraOut, IntentConfigOut, IntentRequest

logger = logging.getLogger(__name__)

router = APIRouter(tags=["console-cameras"], dependencies=[Depends(require_auth)])


# ── In-memory caches ─────────────────────────────────────────────────────────

# Snapshot cache: camera_id -> snapshot record
_snapshot_cache: dict[str, CameraSnapshotRecord] = {}
SNAPSHOT_TTL = 30  # seconds

# Resolved source URL cache: raw_url -> (resolved_url, timestamp)
_resolved_url_cache: dict[str, tuple[str, float]] = {}
RESOLVED_URL_TTL = 300  # 5 minutes (YouTube URLs expire)


def _snapshot_is_fresh(snapshot: CameraSnapshotRecord) -> bool:
    """Return True when a snapshot capture is within the freshness TTL."""
    return time.time() - snapshot.captured_at_epoch <= SNAPSHOT_TTL


def _get_cached_snapshot(camera_id: str) -> CameraSnapshotRecord | None:
    """Return cached snapshot record if fresh, else None."""
    entry = _snapshot_cache.get(camera_id)
    if entry is None:
        return None
    if not _snapshot_is_fresh(entry):
        return None
    return entry


def _put_cached_snapshot(
    camera_id: str,
    jpeg_bytes: bytes,
    captured_at: str,
    captured_at_epoch: float | None = None,
) -> CameraSnapshotRecord:
    """Store snapshot in the in-memory cache."""
    snapshot = CameraSnapshotRecord(
        jpeg_bytes=jpeg_bytes,
        captured_at=captured_at,
        captured_at_epoch=captured_at_epoch
        if captured_at_epoch is not None
        else time.time(),
    )
    _snapshot_cache[camera_id] = snapshot
    return snapshot


def _cache_snapshot_record(camera_id: str, snapshot: CameraSnapshotRecord) -> None:
    """Store an existing snapshot record in the in-memory cache."""
    _snapshot_cache[camera_id] = snapshot


def _get_cached_resolved_url(source_url: str) -> str | None:
    """Return cached resolved URL if fresh, else None."""
    entry = _resolved_url_cache.get(source_url)
    if entry is None:
        return None
    resolved, ts = entry
    if time.monotonic() - ts > RESOLVED_URL_TTL:
        return None
    return resolved


def _put_cached_resolved_url(source_url: str, resolved: str) -> None:
    """Store resolved URL in cache."""
    _resolved_url_cache[source_url] = (resolved, time.monotonic())


# ── Helpers ──────────────────────────────────────────────────────────────────


def _get_store(request: Request):
    store = getattr(request.app.state, "event_store", None)
    if store is None:
        raise HTTPException(503, "Event store not initialized")
    return store


async def _resolve_source_cached(source_url: str) -> str:
    """Resolve source URL with caching for YouTube/HLS."""
    cached = _get_cached_resolved_url(source_url)
    if cached is not None:
        return cached

    from cortex.source_resolver import resolve_source

    resolved = await asyncio.to_thread(resolve_source, source_url)
    _put_cached_resolved_url(source_url, resolved)
    return resolved


async def _capture_snapshot(source_url: str) -> bytes:
    """Capture a single JPEG frame from a source URL via ffmpeg."""
    from cortex.source_resolver import detect_source_type

    resolved = await _resolve_source_cached(source_url)
    source_type = detect_source_type(source_url)

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        ffmpeg_args = ["ffmpeg", "-y"]
        if source_type == "rtsp":
            ffmpeg_args += ["-rtsp_transport", "tcp"]
        ffmpeg_args += ["-i", resolved, "-frames:v", "1", "-q:v", "2", tmp_path]

        proc = await asyncio.create_subprocess_exec(
            *ffmpeg_args,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await asyncio.wait_for(proc.wait(), timeout=15.0)

        if proc.returncode != 0:
            msg = f"ffmpeg failed (exit {proc.returncode})"
            raise RuntimeError(msg)

        with open(tmp_path, "rb") as f:
            frame_bytes = f.read()

        if not frame_bytes:
            msg = "ffmpeg produced empty output"
            raise RuntimeError(msg)

        return frame_bytes
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


async def _verify_camera_ownership(camera_id: str, request: Request, store) -> dict:
    from api.routers.auth import get_tenant_camera_ids

    allowed_ids = await get_tenant_camera_ids(request, store)
    if allowed_ids is not None and camera_id not in allowed_ids:
        raise HTTPException(404, f"Camera {camera_id} not found")

    cameras = await store.list_cameras()
    cam = next((c for c in cameras if c["id"] == camera_id), None)
    if cam is None:
        raise HTTPException(404, f"Camera {camera_id} not found")
    return cam


def _snapshot_headers(snapshot: CameraSnapshotRecord, source: str) -> dict[str, str]:
    return {
        "Cache-Control": "no-store",
        "X-Frame-Captured-At": snapshot.captured_at,
        "X-Frame-Source": source,
    }


def _snapshot_response(snapshot: CameraSnapshotRecord, source: str) -> Response:
    return Response(
        content=snapshot.jpeg_bytes,
        media_type="image/jpeg",
        headers=_snapshot_headers(snapshot, source),
    )


def _snapshot_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


async def _capture_and_store_snapshot(
    camera_id: str, source_url: str, store
) -> CameraSnapshotRecord:
    frame_bytes = await _capture_snapshot(source_url)
    captured_at = _snapshot_now()
    snapshot = _put_cached_snapshot(camera_id, frame_bytes, captured_at)
    await store.save_camera_snapshot(camera_id, frame_bytes, captured_at=captured_at)
    return snapshot


async def _grab_stream_frame_from_manager(
    camera_id: str, store, manager
) -> CameraSnapshotRecord | None:
    """Grab a JPEG from an active stream session via the StreamManager.

    Returns a CameraSnapshotRecord if a frame was captured, or None if
    no active session exists for this camera.
    """
    sessions = manager.find_sessions_by_camera(camera_id)
    active_session = next(
        (
            s
            for s in sessions
            if s.state == SessionState.ACTIVE and s.media_buffer is not None
        ),
        None,
    )

    if active_session is None:
        return None

    try:
        result = await active_session.media_buffer.get_frame(timeout_seconds=5.0)
    except FrameCaptureError:
        logger.warning("Frame decode failed for camera %s stream session", camera_id)
        return None

    if result is None:
        return None

    frame_arr, _ts = result
    ok, jpeg_buf = cv2.imencode(".jpg", frame_arr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        logger.warning("JPEG encode failed for camera %s", camera_id)
        return None

    jpeg_bytes = bytes(jpeg_buf.tobytes())
    captured_at = _snapshot_now()
    snapshot = _put_cached_snapshot(camera_id, jpeg_bytes, captured_at)
    await store.save_camera_snapshot(camera_id, jpeg_bytes, captured_at=captured_at)
    return snapshot


# ── Endpoints ────────────────────────────────────────────────────────────────


@router.get("/api/cameras", response_model=list[CameraOut])
async def list_cameras(request: Request):
    """List all cameras with snapshot availability and event counts. Filtered by tenant."""
    store = _get_store(request)
    rows = await store.list_cameras()

    # Server-side tenant filtering
    from api.routers.auth import get_tenant_camera_ids

    allowed_ids = await get_tenant_camera_ids(request, store)
    if allowed_ids is not None:
        allowed_id_set = set(allowed_ids)
        rows = [r for r in rows if r["id"] in allowed_id_set]

    # Get recent event counts per camera (last 24h, so demo data always shows)
    from datetime import datetime, timedelta, timezone

    recent_start = (datetime.now(timezone.utc) - timedelta(hours=48)).isoformat()
    db = store._db
    event_counts: dict[str, int] = {}
    if db:
        cursor = await db.execute(
            "SELECT camera_id, COUNT(*) FROM events WHERE timestamp >= ? GROUP BY camera_id",
            (recent_start,),
        )
        event_counts = {r[0]: r[1] for r in await cursor.fetchall()}

    result = []
    for r in rows:
        # Sanitize source_url to hide credentials (e.g. rtsp://admin:pass@host)
        if "source_url" in r and r["source_url"]:
            r = dict(r)  # don't mutate original
            r["source_url"] = re.sub(r"://[^@]+@", "://***@", r["source_url"])
        cam = CameraOut(**r)
        cam_id = cam.id
        cam.events_today = event_counts.get(cam_id, 0)
        # Check in-memory cache first, then disk
        has = _get_cached_snapshot(cam_id) is not None
        if not has:
            disk_snapshot = await store.get_camera_snapshot_record(cam_id)
            if disk_snapshot is not None:
                has = True
                if _snapshot_is_fresh(disk_snapshot):
                    _cache_snapshot_record(cam_id, disk_snapshot)
        cam.has_snapshot = has
        cam.snapshot_url = f"/api/cameras/{cam_id}/snapshot" if has else ""
        result.append(cam)
    return result


@router.post("/api/cameras", response_model=CameraOut)
async def create_camera(
    request: Request, body: CameraIn, user: dict = Depends(require_auth)
):
    """Register a new camera. Returns 201 if created, 200 if already existed (idempotent)."""
    store = _get_store(request)
    camera_payload = body.model_dump()
    camera_payload["tenant"] = user["tenant"]
    cam_id, was_created = await store.create_camera(camera_payload)
    cam = await store.get_camera(cam_id)
    if cam is None:
        raise HTTPException(500, "Failed to create camera")

    if was_created:
        return JSONResponse(content=cam, status_code=201)
    return cam


@router.delete("/api/cameras/{camera_id}", status_code=204)
async def delete_camera(
    request: Request, camera_id: str, user: dict = Depends(require_auth)
):
    """Delete a camera."""
    store = _get_store(request)
    await _verify_camera_ownership(camera_id, request, store)
    deleted = await store.delete_camera(camera_id)
    if not deleted:
        raise HTTPException(404, f"Camera {camera_id} not found")
    # Clean up cache
    _snapshot_cache.pop(camera_id, None)


DEFAULT_INTENT_CONFIG: dict = {
    "persona": "general",
    "customer_prompt": (
        "Describe this person: age, gender, clothing, items carried, activity. One sentence."
    ),
    "scene_prompt": (
        "Describe: number of people, busyness 1-10, what people are doing. Be specific."
    ),
    "report_type": "investment",
    "key_metrics": ["foot_traffic", "demographics", "behavioral"],
    "report_focus": "General activity patterns and demographics",
    "comparison_target": "",
}

_GEMINI_SYSTEM_PROMPT = """You are configuring an AI video surveillance system.
The user described their monitoring goal:
"{user_intent}"

Translate this into a structured JSON config with these fields:
{{
  "persona": "investment_analyst" or "security_officer" or "operations_manager" or "general",
  "customer_prompt": "VLM prompt for describing each person detected",
  "scene_prompt": "VLM prompt for periodic scene analysis",
  "report_type": "investment" or "security" or "operations",
  "key_metrics": ["foot_traffic", "demographics", "order_analysis", "dwell_time", etc],
  "report_focus": "what the daily report should emphasize",
  "comparison_target": "what to compare against (e.g. company reported numbers)"
}}
Return ONLY valid JSON, no explanation."""


async def _call_llm_intent(intent: str) -> dict:
    """Call LLM to translate natural language intent to structured config."""
    from cortex.llm import async_llm_complete

    prompt = _GEMINI_SYSTEM_PROMPT.replace("{user_intent}", intent)

    try:
        text = await async_llm_complete(prompt, temperature=0.3, max_tokens=512)
    except ValueError:
        logger.warning("LLM_API_KEY not set, returning default intent config")
        return dict(DEFAULT_INTENT_CONFIG)

    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
    if text.endswith("```"):
        text = text[: text.rfind("```")]
    return json.loads(text.strip())


@router.post("/api/cameras/{camera_id}/start-watch")
async def start_camera_watch(
    request: Request, camera_id: str, user: dict = Depends(require_auth)
):
    """Start watching a registered camera with auto-configured conditions.

    Uses the camera's intent_config to generate VLM conditions.
    Passes camera_id so metrics/events are stored to the right camera.
    Returns the watch_id for the SSE stream.
    """
    store = _get_store(request)
    cam = await _verify_camera_ownership(camera_id, request, store)

    intent_config = cam.get("intent_config", {})
    if isinstance(intent_config, str):
        intent_config = json.loads(intent_config) if intent_config else {}

    # Generate watch condition from intent
    customer_prompt = intent_config.get(
        "customer_prompt",
        "Describe this person: age, gender, clothing, items carried, activity. One sentence.",
    )
    watch_condition = cam.get("watch_condition", "")
    if not watch_condition:
        watch_condition = customer_prompt

    from api.models import WatchCondition, WatchRequest

    watch_request = WatchRequest(
        source=cam["source_url"],
        conditions=[WatchCondition(id="main", question=watch_condition)],
        fps=1.0,
        camera_id=camera_id,
        camera_name=cam.get("name", camera_id),
        enable_counting=True,
    )

    # Forward to the main watch endpoint
    # We can't directly call it since it's on the app, so return the config
    return {
        "camera_id": camera_id,
        "camera_name": cam.get("name", ""),
        "watch_config": watch_request.model_dump(),
        "intent_config": intent_config,
        "instructions": "POST this watch_config to /v1/watch to start the SSE stream",
    }


@router.post(
    "/api/cameras/{camera_id}/configure-intent", response_model=IntentConfigOut
)
async def configure_intent(
    request: Request,
    camera_id: str,
    body: IntentRequest,
    user: dict = Depends(require_auth),
):
    """Translate a natural language monitoring intent into structured VLM config via Gemini."""
    store = _get_store(request)
    await _verify_camera_ownership(camera_id, request, store)

    intent_text = body.intent.strip()
    if not intent_text:
        config = dict(DEFAULT_INTENT_CONFIG)
    else:
        try:
            config = await _call_llm_intent(intent_text)
        except Exception as exc:
            logger.error("Gemini call failed for camera %s: %s", camera_id, exc)
            config = dict(DEFAULT_INTENT_CONFIG)

    await store.update_camera_intent(camera_id, intent_text, config)
    return IntentConfigOut(**config)


@router.get("/api/cameras/{camera_id}/snapshot")
async def camera_snapshot(
    request: Request, camera_id: str, user: dict = Depends(require_auth)
):
    """Return a snapshot for a camera.

    Resolution order:
      1. In-memory cache (30s TTL) — instant, no I/O
      2. Disk cache (30s TTL) — file read, no ffmpeg
      3. Active stream session → MediaBuffer.get_frame() → JPEG encode
      4. No active session → 503 (camera offline)
    """
    store = _get_store(request)
    await _verify_camera_ownership(camera_id, request, store)
    force_fresh = request.query_params.get("fresh", "").lower() in {"1", "true", "yes"}

    if not force_fresh:
        cached = _get_cached_snapshot(camera_id)
        if cached is not None:
            return _snapshot_response(cached, "memory_cache")

        disk_snapshot = await store.get_camera_snapshot_record(camera_id)
        if disk_snapshot is not None and _snapshot_is_fresh(disk_snapshot):
            _cache_snapshot_record(camera_id, disk_snapshot)
            return _snapshot_response(disk_snapshot, "disk_cache")

    stream_manager = getattr(request.app.state, "stream_manager", None)

    if stream_manager is not None:
        snapshot = await _grab_stream_frame_from_manager(
            camera_id, store, stream_manager
        )
        if snapshot is not None:
            return _snapshot_response(snapshot, "stream")

    raise HTTPException(
        503, f"Camera {camera_id} is offline — no active stream session"
    )


# ── Auto-Calibration ─────────────────────────────────────────────────────────


@router.post("/api/cameras/{camera_id}/calibrate")
async def calibrate_camera(
    request: Request, camera_id: str, user: dict = Depends(require_auth)
):
    """Auto-calibrate counting correction factor using Gemini cloud vision.

    Captures 5 frames from the camera, sends to Gemini for accurate counting,
    compares with YOLO detections, and computes optimal correction_factor.
    Cost: ~$0.05 per calibration.
    """
    store = _get_store(request)
    cam = await _verify_camera_ownership(camera_id, request, store)

    source_url = cam["source_url"]

    # Capture 5 frames
    frames = []
    for i in range(5):
        try:
            jpeg_bytes = await _capture_snapshot(source_url)
            frame_arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            frame_bgr = cv2.imdecode(frame_arr, cv2.IMREAD_COLOR)
            if frame_bgr is not None:
                frames.append(frame_bgr)
            if i < 4:
                await asyncio.sleep(2)  # space out captures for diversity
        except Exception as e:
            logger.warning("Calibration frame %d failed for %s: %s", i, camera_id, e)

    if len(frames) < 2:
        raise HTTPException(502, f"Could only capture {len(frames)} frames (need ≥2)")

    # Run calibration via shared YOLO service
    from cortex.calibration import calibrate_counter
    from cortex.detector import detect as _shared_detect

    result = await asyncio.to_thread(calibrate_counter, _shared_detect, frames)

    # Store correction factor in camera config
    intent_config = cam.get("intent_config", {})
    if isinstance(intent_config, str):
        intent_config = json.loads(intent_config) if intent_config else {}
    intent_config["correction_factor"] = result.correction_factor
    intent_config["calibration_confidence"] = result.confidence
    intent_config["calibrated_at"] = _iso_now()
    await store.update_camera_intent(camera_id, cam.get("intent", ""), intent_config)

    return {
        "camera_id": camera_id,
        "correction_factor": result.correction_factor,
        "confidence": result.confidence,
        "frames_used": result.frames_used,
        "cloud_counts": result.cloud_counts,
        "yolo_counts": result.yolo_counts,
        "cloud_model": result.cloud_model,
        "cost_estimate": f"${result.frames_used * 0.01:.2f}",
    }


# ── Auto-Scene Detection ────────────────────────────────────────────────────


_SCENE_DETECT_PROMPT = """Analyze this camera image and determine:
1. Scene type: retail, security, parking, warehouse, office, restaurant, or general
2. Camera angle: overhead, eye-level, or angled
3. Best monitoring approach for this scene

Return ONLY valid JSON:
{{
  "scene_type": "retail|security|parking|warehouse|office|restaurant|general",
  "camera_angle": "overhead|eye_level|angled",
  "persona": "investment_analyst|security_officer|operations_manager|general",
  "customer_prompt": "one-line VLM prompt for describing each detected person",
  "scene_prompt": "one-line VLM prompt for periodic scene description",
  "report_type": "investment|security|operations",
  "key_metrics": ["list", "of", "relevant", "metrics"],
  "report_focus": "what daily reports should emphasize"
}}"""


async def _auto_detect_scene(source_url: str) -> dict:
    """Capture a frame and use Gemini to auto-detect scene type and configure intent."""
    try:
        # Capture one frame
        jpeg_bytes = await _capture_snapshot(source_url)

        from cortex.llm import async_llm_complete_vision

        text = await async_llm_complete_vision(
            _SCENE_DETECT_PROMPT,
            jpeg_bytes,
            temperature=0.2,
            max_tokens=512,
        )
        text = text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[: text.rfind("```")]

        config = json.loads(text.strip())
        logger.info(
            "Auto-detected scene: %s (angle: %s)",
            config.get("scene_type"),
            config.get("camera_angle"),
        )
        return config

    except Exception as e:
        logger.warning("Auto-scene detection failed: %s", e)
        return dict(DEFAULT_INTENT_CONFIG)


@router.post("/api/cameras/{camera_id}/auto-setup")
async def auto_setup_camera(
    request: Request, camera_id: str, user: dict = Depends(require_auth)
):
    """Zero-config camera setup: auto-detect scene + auto-calibrate.

    1. Captures a frame → Gemini detects scene type → configures intent/prompts
    2. Captures 5 frames → calibrates counting correction factor
    All automatic, zero user input needed.
    """
    store = _get_store(request)
    cam = await _verify_camera_ownership(camera_id, request, store)

    source_url = cam["source_url"]

    # Step 1: Auto-detect scene
    scene_config = await _auto_detect_scene(source_url)
    scene_type = scene_config.get("scene_type", "general")
    scene_config["auto_detected"] = True
    scene_config["setup_at"] = _iso_now()

    # Save intent config
    intent_text = f"Auto-detected: {scene_type} scene"
    await store.update_camera_intent(camera_id, intent_text, scene_config)

    # Step 2: Auto-calibrate (capture 5 frames, compare YOLO vs Gemini)
    calibration_result = None
    try:
        frames = []
        for i in range(5):
            try:
                jpeg_bytes = await _capture_snapshot(source_url)
                frame_arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
                frame_bgr = cv2.imdecode(frame_arr, cv2.IMREAD_COLOR)
                if frame_bgr is not None:
                    frames.append(frame_bgr)
                if i < 4:
                    await asyncio.sleep(2)
            except Exception:
                pass

        if len(frames) >= 2:
            from cortex.calibration import calibrate_counter
            from cortex.detector import detect as _shared_detect

            cal = await asyncio.to_thread(calibrate_counter, _shared_detect, frames)
            calibration_result = {
                "correction_factor": cal.correction_factor,
                "confidence": cal.confidence,
                "frames_used": cal.frames_used,
            }
            # Update config with calibration
            scene_config["correction_factor"] = cal.correction_factor
            scene_config["calibration_confidence"] = cal.confidence
            scene_config["calibrated_at"] = _iso_now()
            await store.update_camera_intent(camera_id, intent_text, scene_config)
    except Exception as e:
        logger.warning("Auto-calibration failed for %s: %s", camera_id, e)

    # Step 3: Save initial snapshot
    try:
        await _capture_and_store_snapshot(camera_id, source_url, store)
    except Exception:
        pass

    return {
        "camera_id": camera_id,
        "scene_type": scene_type,
        "scene_config": scene_config,
        "calibration": calibration_result,
        "status": "ready",
    }


def _iso_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


@router.post("/api/cameras/refresh-snapshots", status_code=202)
async def refresh_snapshots(
    request: Request,
    background_tasks: BackgroundTasks,
    user: dict = Depends(require_auth),
):
    """Trigger background snapshot refresh for all cameras.

    Returns 202 immediately. Snapshots are captured in the background
    and cached for subsequent requests.
    """
    store = _get_store(request)

    from api.routers.auth import get_tenant_camera_ids

    allowed_ids = await get_tenant_camera_ids(request, store)

    cameras = await store.list_cameras()
    if allowed_ids is not None:
        cameras = [c for c in cameras if c["id"] in allowed_ids]

    if not cameras:
        return {"status": "no cameras"}

    async def _refresh_all(camera_list: list[dict], st) -> None:
        """Capture snapshots for all cameras concurrently."""

        async def _refresh_one(cam: dict) -> None:
            cam_id = cam["id"]
            try:
                await _capture_and_store_snapshot(cam_id, cam["source_url"], st)
                logger.info("Refreshed snapshot for camera %s", cam_id)
            except Exception:
                logger.warning(
                    "Failed to refresh snapshot for camera %s", cam_id, exc_info=True
                )

        await asyncio.gather(*[_refresh_one(c) for c in camera_list])

    background_tasks.add_task(_refresh_all, cameras, store)

    return {"status": "refreshing", "camera_count": len(cameras)}
