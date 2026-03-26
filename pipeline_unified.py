#!/usr/bin/env python3
"""Unified pipeline — same architecture for any video source.

Every camera goes through the same layers:
  1. CAPTURE  — get frame (RTSP stream / HLS poll / file)
  2. DETECT   — YOLO v10n (tiled, crops)
  3. DESCRIBE — Qwen3.5-VL-4B (crop-then-describe + full scene)
  4. REMEMBER — 4-layer agent memory (working/episodic/semantic/procedural)
  5. ASSESS   — anomaly detection + change detection
  6. STORE    — SQLite events + metrics + snapshot

Usage:
    # RTSP camera (persistent stream, MOG2 motion detection)
    python pipeline_unified.py --source rtsp --camera-id cam_home_front --hours 8

    # EarthCam HLS (polling every N seconds)
    python pipeline_unified.py --source earthcam --earthcam-id timessquare --camera-id cam_timessquare --interval 120 --hours 8

    # Video file (for testing)
    python pipeline_unified.py --source file --file /path/to/video.mp4 --camera-id cam_test --hours 1
"""

import argparse
import asyncio
import base64
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("trio.pipeline")

DB_PATH = str(Path(__file__).parent.parent / "trio-core" / "data" / "trio_console.db")


INFERENCE_URL = os.environ.get("TRIO_INFERENCE_URL", "http://localhost:8000")


class UnifiedPipeline:
    """Unified pipeline: same cognitive architecture for any video source.

    Uses trio-core's shared inference API (VLM + YOLO loaded once in server).
    Pipeline processes are lightweight — no local model loading.
    """

    def __init__(self, camera_id: str, camera_name: str):
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.memory = None
        self.mem_agent = None
        self.tracker = None
        self.entity_tracker = None
        self.synthesis = None
        self.stats = {"frames": 0, "events_stored": 0, "vlm_calls": 0, "insights_generated": 0}

    # ── Layer 0: Init ──

    def init_components(self):
        """Initialize cognitive components (memory only — models are in trio-core server)."""
        from cortex.memory import AgentMemory
        from cortex.memory_agent import MemoryAgent
        from cortex.scene_tracker import SceneTracker
        from cortex.entity_tracker import EntityTracker
        from cortex.synthesis import SynthesisEngine

        mem_dir = str(Path(__file__).parent / "memory_store")
        self.memory = AgentMemory(mem_dir)
        self.mem_agent = MemoryAgent(self.memory)
        self.tracker = SceneTracker()
        self.entity_tracker = EntityTracker(mem_dir)

        # Synthesis engine (baseline + dwell + patterns + insights)
        self.synthesis = SynthesisEngine(DB_PATH, mem_dir)
        self.synthesis.load()

        baseline = self.memory.get_baseline(self.camera_id, self.camera_name)
        logger.info("Components ready (inference via %s) | Memory: %d episodes, %d obs, %d vehicles (%d regular)",
                     INFERENCE_URL,
                     len(self.memory.episodic), baseline.total_observations,
                     len(baseline.known_vehicles),
                     sum(1 for v in baseline.known_vehicles if v.is_regular))

    # ── Layer 1: Detect (YOLO via trio-core API) ──

    def detect(self, frame_bgr: np.ndarray) -> dict:
        import httpx
        _, jpeg_buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        b64 = base64.b64encode(jpeg_buf.tobytes()).decode()
        try:
            resp = httpx.post(f"{INFERENCE_URL}/api/inference/detect",
                              json={"image_b64": b64}, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning("YOLO detect failed: %s", e)
            return {"people_count": 0, "vehicle_count": 0, "by_class": {}, "crops_b64": []}

    # ── Layer 2: Describe (VLM via trio-core API) ──

    def describe(self, frame_bgr: np.ndarray, crops: list, timestamp: str) -> tuple[str, dict]:
        import httpx
        _, jpeg_buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        b64 = base64.b64encode(jpeg_buf.tobytes()).decode()

        try:
            resp = httpx.post(f"{INFERENCE_URL}/api/inference/crop-describe",
                              json={"image_b64": b64, "crops": crops, "max_crops": 3},
                              timeout=120)
            resp.raise_for_status()
            data = resp.json()
            return data.get("description", ""), data.get("entities") or {}
        except Exception as e:
            logger.warning("VLM describe failed: %s", e)
            return "", {}

    # ── Layer 3: Remember (4-layer memory) ──

    def remember(self, entities: dict, desc: str, people: int, vehicles: int):
        mem_actions = self.mem_agent.process_observation(
            self.camera_id, self.camera_name, entities, desc,
            {"people_count": people, "vehicle_count": vehicles})
        logger.info("  Memory: %d actions (%s)", len(mem_actions),
                     ", ".join(f"{getattr(a,'action','?')}:{getattr(a,'target','')}" for a in mem_actions[:5]))
        return mem_actions

    # ── Layer 4: Assess (anomaly + change) ──

    def assess(self, entities: dict, desc: str) -> tuple[str, str]:
        change = self.tracker.detect_changes(entities, desc)
        anomaly = self.memory.assess_anomaly(self.camera_id, entities)
        severity = anomaly.get("severity", "info") if isinstance(anomaly, dict) else "info"
        change_detail = anomaly.get("anomalies", []) if isinstance(anomaly, dict) else []
        change_type = change.get("change_type", "none") if isinstance(change, dict) else getattr(change, "change_type", "none")
        change_str = "; ".join(change_detail) if change_detail else change_type

        if severity in ("high", "critical"):
            logger.info("  ANOMALY [%s]: %s", severity, change_str[:100])

        return change_str, severity

    # ── Layer 5: Store (SQLite + disk) ──

    async def store(self, desc: str, jpeg: bytes, entities: dict,
                    people: int, vehicles: int, change: str, severity: str):
        import aiosqlite
        now = datetime.now(timezone.utc).isoformat()
        eid = f"evt_{uuid.uuid4().hex[:12]}"
        alert = severity in ("high", "critical")

        merged = dict(entities)
        merged["yolo_people"] = people
        merged["yolo_vehicles"] = vehicles
        merged["severity"] = severity
        merged["change"] = change

        # Save frame
        frame_dir = str(Path(DB_PATH).parent / "frames" / self.camera_id)
        os.makedirs(frame_dir, exist_ok=True)
        frame_path = os.path.join(frame_dir, f"{eid}.jpg")
        with open(frame_path, "wb") as f:
            f.write(jpeg)

        # Update latest snapshot
        with open(os.path.join(frame_dir, "latest.jpg"), "wb") as f:
            f.write(jpeg)

        frame_rel = f"{self.camera_id}/{eid}.jpg"

        async with aiosqlite.connect(DB_PATH) as db:
            await db.execute(
                "INSERT INTO events (id,timestamp,camera_id,camera_name,description,frame_path,alert_triggered,metadata_json) VALUES (?,?,?,?,?,?,?,?)",
                (eid, now, self.camera_id, self.camera_name, desc, frame_rel, 1 if alert else 0, json.dumps(merged)))
            await db.execute(
                "INSERT INTO metrics (id,timestamp,camera_id,metric_type,value,confidence,metadata_json) VALUES (?,?,?,?,?,?,?)",
                (f"met_{uuid.uuid4().hex[:12]}", now, self.camera_id, "people_count", people, 0.9,
                 json.dumps({"source": "yolo+vlm"})))
            await db.commit()

        self.stats["events_stored"] += 1
        logger.info("  Stored %s [%s] | %d total", eid, severity, self.stats["events_stored"])

        # Save memory every event (pipelines are lightweight now, disk writes are cheap)
        if self.stats["events_stored"] % 2 == 0 or self.stats["events_stored"] <= 5:
            self.memory.save()
            patterns = self.mem_agent.detect_patterns(self.camera_id)
            if patterns:
                logger.info("  PATTERNS (%d):", len(patterns))
                for p in patterns:
                    logger.info("    [%s] %s", getattr(p, "type", p.get("type", "?") if isinstance(p, dict) else "?"), getattr(p, "description", p.get("description", "") if isinstance(p, dict) else str(p)))

    # ── Full pipeline: frame → detect → (changed?) → describe → remember → assess → store ──

    _last_counts: tuple[int, int] = (-1, -1)
    _unchanged_streak: int = 0
    _force_vlm_every: int = 10  # force VLM every N frames even if unchanged (baseline refresh)

    async def process_frame(self, frame_bgr: np.ndarray, jpeg: bytes,
                            temporal_context: str = ""):
        """Run the full cognitive pipeline on a single frame.

        YOLO runs on every frame (cheap, ~50ms). VLM only runs when
        the scene actually changed (people/vehicle count differs from last frame).
        This saves ~90% of GPU time on static scenes.

        temporal_context: e.g. "people changed from 3 to 5" — injected into VLM prompt.
        """
        from cortex.metrics import get_metrics
        m = get_metrics(self.camera_id)

        self.stats["frames"] += 1
        m.increment("frames_processed")
        t0 = time.time()
        now_str = datetime.now().strftime("%H:%M:%S")

        # Layer 1: Detect (cheap — YOLO via trio-core API, ~50ms)
        with m.measure("yolo"):
            yolo = self.detect(frame_bgr)
        people = yolo["people_count"]
        vehicles = yolo["vehicle_count"]
        current = (people, vehicles)
        m.record_gauge("yolo.people", people)
        m.record_gauge("yolo.vehicles", vehicles)
        m.record_gauge("yolo.detections", people + vehicles)

        # Check if scene changed (skip VLM if nothing changed)
        changed = current != self._last_counts
        self._unchanged_streak = 0 if changed else self._unchanged_streak + 1
        force_refresh = self._unchanged_streak >= self._force_vlm_every

        if not changed and not force_refresh:
            m.increment("vlm_skipped")
            return

        self._last_counts = current
        crops = yolo.get("crops_b64", yolo.get("crops", []))

        if force_refresh and not changed:
            logger.info("[%s] Periodic refresh (%dp, %dv) — running VLM", now_str, people, vehicles)
            self._unchanged_streak = 0

        # Layer 2: Describe (expensive — VLM via trio-core API, ~10-30s)
        with m.measure("vlm"):
            desc, entities = self.describe(frame_bgr, crops,
                                            f"{now_str} | {temporal_context}" if temporal_context else now_str)
        entities["people_count"] = people
        self.stats["vlm_calls"] += 1
        m.increment("vlm_calls")
        m.record_gauge("vlm.description_length", len(desc))
        logger.info("[%s] %d people, %d vehicles (%.1fs) | %s",
                     now_str, people, vehicles, time.time() - t0, desc[:80])

        # Layer 2.5: Entity Identity
        with m.measure("entity_tracking"):
            tracked_entities = self._track_entities(entities, yolo, desc)
        m.record_gauge("entities.matched", len(tracked_entities) if tracked_entities else 0)
        if tracked_entities:
            entity_names = self.entity_tracker.entity_names_for_description(tracked_entities)
            # Enrich description with tracked entity names
            desc = f"{desc} [Entities: {entity_names}]"
            # Store tracked entity IDs in the entities dict for downstream use
            entities["tracked_entities"] = [
                {"entity_id": te.entity_id, "display_name": te.display_name,
                 "confidence": te.confidence, "times_seen": te.times_seen,
                 "is_regular": te.is_regular}
                for te in tracked_entities
            ]

        # Layer 3: Remember
        with m.measure("memory"):
            self.remember(entities, desc, people, vehicles)

        # Layer 4: Assess
        with m.measure("assess"):
            change, severity = self.assess(entities, desc)
        m.record_gauge("assess.severity", {"info": 0, "medium": 1, "high": 2, "critical": 3}.get(severity, 0))

        # Layer 5: Synthesize (baseline + dwell + anomaly scoring)
        with m.measure("synthesis"):
            insights = self.synthesis.process_event(
                self.camera_id, people, vehicles, entities, desc,
                datetime.now(timezone.utc).isoformat())
        if insights:
            self.stats["insights_generated"] += len(insights)
            m.increment("insights_generated", len(insights))
            for ins in insights:
                logger.info("  INSIGHT [%s] %s: %s",
                             ins.severity, ins.insight_type, ins.narrative[:100])

        # Layer 6: Store
        with m.measure("store"):
            await self.store(desc, jpeg, entities, people, vehicles, change, severity)
        m.increment("events_stored")

        # Record end-to-end latency
        m.record_gauge("pipeline.e2e_ms", (time.time() - t0) * 1000)

        # Periodic metrics save (every 5 events, shared via file for API server)
        if self.stats["events_stored"] % 5 == 0:
            from cortex.metrics import save_metrics
            save_metrics(str(Path(__file__).parent / "memory_store" / "pipeline_metrics.json"))

    def _track_entities(self, entities: dict, yolo: dict, desc: str) -> list:
        """Extract detections from VLM entities + YOLO crops and match to tracked entities.

        Builds detection dicts from:
          - entities["vehicles"] — VLM-extracted vehicle descriptions with optional bbox
          - entities["persons"]  — VLM-extracted person descriptions with optional bbox
          - yolo["crops_b64"]    — YOLO crop metadata (has bbox coordinates)
        """
        from cortex.entity_tracker import normalize_appearance_key

        if not self.entity_tracker:
            return []

        detections = []

        # Extract vehicles from VLM entities
        for v in entities.get("vehicles", []):
            raw = ""
            color = v.get("color", "")
            brand = v.get("brand", "")
            vtype = v.get("type", "")
            raw = f"{color} {brand} {vtype}".strip()
            if not raw or len(raw) < 3:
                continue

            # Try to get centroid from crop bbox if available
            centroid = v.get("centroid", (0.0, 0.0))
            bbox = v.get("bbox")
            if bbox and not any(centroid):
                centroid = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)

            detections.append({
                "description": raw,
                "centroid": centroid,
                "type": "vehicle",
            })

        # Extract persons from VLM entities
        for p in entities.get("persons", []):
            raw = ""
            attire = p.get("attire", "")
            role = p.get("role", "")
            raw = f"{attire} {role}".strip()
            if not raw or len(raw) < 3:
                continue

            centroid = p.get("centroid", (0.0, 0.0))
            bbox = p.get("bbox")
            if bbox and not any(centroid):
                centroid = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)

            detections.append({
                "description": raw,
                "centroid": centroid,
                "type": "person",
            })

        if not detections:
            return []

        tracked = self.entity_tracker.process_detections(detections, self.camera_id)

        # Periodic save (every 5 events)
        if self.stats["events_stored"] % 5 == 0:
            self.entity_tracker.save()

        return tracked

    def finish(self):
        """Final save on shutdown."""
        self.memory.save()
        self.synthesis.save()
        if self.entity_tracker:
            self.entity_tracker.save()
        logger.info("Final save: %d episodes, %d obs, %d insights generated",
                     len(self.memory.episodic),
                     self.memory.get_baseline(self.camera_id, self.camera_name).total_observations,
                     self.stats["insights_generated"])


# ═══════════════════════════════════════════════════════════════════════════
# Source adapters — different ways to get frames
# ═══════════════════════════════════════════════════════════════════════════

async def run_rtsp(pipeline: UnifiedPipeline, rtsp_url: str, hours: float):
    """RTSP source: persistent ffmpeg stream + MOG2 motion detection."""
    from cortex.stream import ContinuousStreamProcessor

    stream = ContinuousStreamProcessor(rtsp_url, fps=2, min_contour_area=800)
    event_queue = asyncio.Queue(maxsize=10)
    await stream.start(event_queue)

    end_time = time.time() + hours * 3600
    logger.info("RTSP source started (%.1f hours)", hours)

    try:
        while time.time() < end_time:
            try:
                event = await asyncio.wait_for(event_queue.get(), timeout=60)
            except asyncio.TimeoutError:
                logger.info("Idle 60s | stream: %d frames, %d motion, %d events",
                             stream.stats["frames_processed"],
                             stream.stats["motion_detected"],
                             pipeline.stats["events_stored"])
                continue

            # Convert stream event to frame for unified pipeline
            frame_rgb = (event.frame_chw.transpose(1, 2, 0) * 255).astype(np.uint8)
            frame_bgr = frame_rgb[:, :, ::-1].copy()

            await pipeline.process_frame(frame_bgr, event.jpeg,
                                          temporal_context=getattr(event, 'temporal_context', ''))
    finally:
        stream.stop()
        pipeline.finish()


async def run_earthcam(pipeline: UnifiedPipeline, cam_key: str, hours: float, interval: int):
    """EarthCam HLS source: continuous stream with MOG2 motion detection.

    Internally refreshes HLS tokens every ~25 minutes (tokens expire at 30min).
    Externally behaves like RTSP — persistent ffmpeg stream → MOG2 → YOLO → VLM.
    """
    from cortex.stream import ContinuousStreamProcessor
    from earthcam_proxy import fetch_stream_url

    # Get initial stream URL
    initial_url = fetch_stream_url(cam_key)
    if not initial_url:
        logger.error("Cannot get initial stream URL for %s", cam_key)
        return

    # URL refresher — called by stream processor on reconnect (token expiry)
    def refresh_url():
        return fetch_stream_url(cam_key)

    stream = ContinuousStreamProcessor(
        initial_url,
        fps=2,
        min_contour_area=800,
        url_refresher=refresh_url,
        ffmpeg_headers="User-Agent: Mozilla/5.0\r\nReferer: https://www.earthcam.com/\r\n",
    )
    event_queue = asyncio.Queue(maxsize=10)
    await stream.start(event_queue)

    end_time = time.time() + hours * 3600
    logger.info("EarthCam continuous stream started: %s (%.1f hours)", cam_key, hours)

    try:
        while time.time() < end_time:
            try:
                event = await asyncio.wait_for(event_queue.get(), timeout=60)
            except asyncio.TimeoutError:
                logger.info("Idle 60s | stream: %d frames, %d motion, %d events",
                             stream.stats["frames_processed"],
                             stream.stats["motion_detected"],
                             pipeline.stats["events_stored"])
                continue

            # Convert stream event to frame for unified pipeline
            frame_rgb = (event.frame_chw.transpose(1, 2, 0) * 255).astype(np.uint8)
            frame_bgr = frame_rgb[:, :, ::-1].copy()

            await pipeline.process_frame(frame_bgr, event.jpeg,
                                          temporal_context=getattr(event, 'temporal_context', ''))
    finally:
        stream.stop()
        pipeline.finish()


async def run_file(pipeline: UnifiedPipeline, file_path: str, hours: float, interval: int):
    """Video file source: read frames from a local file."""
    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        logger.error("Failed to open: %s", file_path)
        return

    end_time = time.time() + hours * 3600
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    logger.info("File source: %s (%.0f fps, every %ds)", file_path, fps, interval)

    while time.time() < end_time:
        ret, frame_bgr = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop
            continue

        _, jpeg_buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        jpeg = jpeg_buf.tobytes()

        await pipeline.process_frame(frame_bgr, jpeg)
        await asyncio.sleep(interval)

    cap.release()
    pipeline.finish()


# ═══════════════════════════════════════════════════════════════════════════

async def main():
    parser = argparse.ArgumentParser(description="Trio Cortex Unified Pipeline")
    parser.add_argument("--source", required=True, choices=["rtsp", "earthcam", "file"])
    parser.add_argument("--camera-id", required=True)
    parser.add_argument("--camera-name", default="")
    parser.add_argument("--hours", type=float, default=4)
    parser.add_argument("--interval", type=int, default=120, help="Seconds between captures (earthcam/file)")

    # Source-specific
    parser.add_argument("--rtsp-url", help="RTSP URL")
    parser.add_argument("--earthcam-id", help="EarthCam camera key")
    parser.add_argument("--file", help="Video file path")

    args = parser.parse_args()

    camera_name = args.camera_name or args.camera_id
    pipeline = UnifiedPipeline(args.camera_id, camera_name)
    pipeline.init_components()

    # Register camera if not exists
    import aiosqlite
    async with aiosqlite.connect(DB_PATH) as db:
        c = await db.execute("SELECT id FROM cameras WHERE id=?", (args.camera_id,))
        if not await c.fetchone():
            now = datetime.now(timezone.utc).isoformat()
            source = args.rtsp_url or f"earthcam://{args.earthcam_id}" or args.file or "unknown"
            await db.execute(
                "INSERT INTO cameras (id,name,source_url,watch_condition,intent,intent_config,enabled,created_at,metadata_json) VALUES (?,?,?,?,?,?,?,?,?)",
                (args.camera_id, camera_name, source, "", "", "{}", 1, now, "{}"))
            await db.commit()
            logger.info("Registered camera: %s", args.camera_id)

    logger.info("=" * 60)
    logger.info("  TRIO UNIFIED PIPELINE")
    logger.info("  Camera: %s (%s)", camera_name, args.camera_id)
    logger.info("  Source: %s", args.source)
    logger.info("  Duration: %.1f hours", args.hours)
    logger.info("  Architecture: Stream → MOG2 → YOLO → (changed?) → VLM → Memory → Store")
    logger.info("=" * 60)

    if args.source == "rtsp":
        if not args.rtsp_url:
            parser.error("--rtsp-url required for RTSP source")
        await run_rtsp(pipeline, args.rtsp_url, args.hours)
    elif args.source == "earthcam":
        if not args.earthcam_id:
            parser.error("--earthcam-id required for EarthCam source")
        await run_earthcam(pipeline, args.earthcam_id, args.hours, 0)
    elif args.source == "file":
        if not args.file:
            parser.error("--file required for file source")
        await run_file(pipeline, args.file, args.hours, args.interval)


if __name__ == "__main__":
    asyncio.run(main())
