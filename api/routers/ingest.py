"""Stream Ingest — receives frames from trio-edge devices.

Endpoints:
  POST /api/stream/ingest — receive a JPEG frame from edge
  POST /api/stream/heartbeat — edge device keepalive
  POST /api/stream/relay — receive raw MPEGTS binary via HTTP POST (camera relay)
"""

from __future__ import annotations

import base64
import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel

from api.routers.auth import _lookup_api_key

logger = logging.getLogger("trio.ingest")

router = APIRouter(prefix="/api/stream", tags=["ingest"])

# Frame buffer: latest frame per camera (for snapshot API)
_latest_frames: dict[str, bytes] = {}

# YOLO counter (lazy-loaded)
_yolo_counter = None


def _get_yolo():
    global _yolo_counter
    if _yolo_counter is None:
        from cortex.counter import PeopleCounter
        model_path = os.environ.get("TRIO_YOLO_MODEL")
        if not model_path:
            # Search in standard locations
            for candidate in [
                Path(__file__).parent.parent.parent / "models" / "yolov10n" / "onnx" / "model.onnx",
                Path.home() / ".cache" / "trio" / "yolov10n.onnx",
            ]:
                if candidate.exists():
                    model_path = str(candidate)
                    break
        if not model_path:
            raise RuntimeError("YOLO model not found. Set TRIO_YOLO_MODEL or place in models/yolov10n/onnx/model.onnx")
        _yolo_counter = PeopleCounter(model_path=model_path, tiled=True, confidence=0.25, correction_factor=1.6)
        logger.info("YOLO loaded: %s", model_path)
    return _yolo_counter


class IngestFrame(BaseModel):
    camera_id: str
    image_b64: str
    timestamp: str = ""
    seq: int = 0


class IngestResponse(BaseModel):
    status: str = "ok"
    people_count: int = 0
    vehicle_count: int = 0


@router.post("/ingest", response_model=IngestResponse)
async def ingest_frame(req: IngestFrame, request: Request):
    """Receive a frame from trio-edge, run YOLO, store for pipeline processing."""
    try:
        jpeg = base64.b64decode(req.image_b64)
    except Exception:
        raise HTTPException(400, "Invalid base64 image")

    if len(jpeg) < 100:
        raise HTTPException(400, "Image too small")

    # Decode JPEG
    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "Invalid JPEG")

    # Store latest frame (for snapshot API)
    _latest_frames[req.camera_id] = jpeg

    # Save to disk for pipeline
    frame_dir = Path(__file__).parent.parent.parent / "data" / "frames" / req.camera_id
    frame_dir.mkdir(parents=True, exist_ok=True)
    with open(frame_dir / "latest.jpg", "wb") as f:
        f.write(jpeg)

    # Run YOLO detection
    try:
        counter = _get_yolo()
        result = counter.process(frame)
        people = result.people_count
        vehicles = result.vehicle_count
    except Exception as e:
        logger.warning("YOLO failed: %s", e)
        people, vehicles = 0, 0

    # Queue frame for pipeline processing (if pipeline is running for this camera)
    # The pipeline polls latest.jpg, so just saving the file is enough

    logger.debug("Ingest %s: %dp %dv (%d bytes)", req.camera_id, people, vehicles, len(jpeg))

    return IngestResponse(people_count=people, vehicle_count=vehicles)


@router.post("/heartbeat")
async def heartbeat(camera_id: str = ""):
    """Edge device keepalive."""
    return {"status": "ok", "camera_id": camera_id, "server_time": time.time()}


@router.get("/snapshot/{camera_id}")
async def get_snapshot(camera_id: str):
    """Get latest frame from edge device."""
    jpeg = _latest_frames.get(camera_id)
    if not jpeg:
        raise HTTPException(404, "No frame available")
    from fastapi.responses import Response
    return Response(content=jpeg, media_type="image/jpeg")


# ---------------------------------------------------------------------------
# Camera Relay — raw MPEGTS binary via HTTP POST
# ---------------------------------------------------------------------------

# Relay buffer: per-camera accumulated MPEGTS chunks
_relay_dir = Path(__file__).parent.parent.parent / "data" / "relay"


@router.post("/relay")
async def relay_ingest(
    request: Request,
    x_api_key: str | None = Header(None),
    camera_id: str = "default",
):
    """Receive raw MPEGTS binary from camera relay (via Cloudflare tunnel).

    Auth via X-API-Key header. Writes chunks to data/relay/{camera_id}/.
    """
    if not x_api_key:
        raise HTTPException(401, "X-API-Key header required")

    record = _lookup_api_key(x_api_key)
    if not record:
        raise HTTPException(401, "Invalid API key")
    if not record["enabled"]:
        raise HTTPException(403, "API key is disabled")

    body = await request.body()
    if len(body) < 188:  # MPEGTS packet = 188 bytes
        raise HTTPException(400, "Payload too small")

    # Save chunk to disk
    cam_dir = _relay_dir / record["tenant"] / camera_id
    cam_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time() * 1000)
    chunk_path = cam_dir / f"{ts}.ts"
    with open(chunk_path, "wb") as f:
        f.write(body)

    # Also maintain a rolling latest.ts for pipeline consumption
    latest_path = cam_dir / "latest.ts"
    with open(latest_path, "wb") as f:
        f.write(body)

    logger.info(
        "Relay %s/%s: %d bytes from tenant=%s",
        camera_id, ts, len(body), record["tenant"],
    )

    return {"status": "ok", "bytes": len(body), "camera_id": camera_id}
