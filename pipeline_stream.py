#!/usr/bin/env python3
"""Trio Pipeline v4 — Continuous Stream Architecture.

Instead of polling every 30s (misses 83% of pedestrians),
watches the RTSP stream continuously:

  RTSP 5fps → MOG2 background subtraction (1ms/frame)
    → Foreground detected → YOLO confirmation (50ms)
    → Object count changed → VLM description (33s)
    → Memory + Storage

Catches people walking through in <1 second.
GPU idle when nothing is happening.

Usage:
    python pipeline_stream.py --hours 4
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        RotatingFileHandler("/tmp/trio_pipeline.log", maxBytes=10*1024*1024, backupCount=3),
    ],
)
logger = logging.getLogger("trio.v4")

DB_PATH = str(Path(__file__).parent.parent / "trio-core" / "data" / "trio_console.db")
MEMORY_DIR = Path(__file__).parent / "memory_store"
ENTITIES_PATH = Path(__file__).parent / "results" / "live_entities_v4.json"

CAMERA_IP = os.environ.get("TRIO_CAMERA_IP", "192.168.86.45")
CAMERA_NAME = os.environ.get("TRIO_CAMERA_NAME", "Home — Front Door")
CAMERA_ID = os.environ.get("TRIO_CAMERA_ID", "cam_home_front")

sys.path.insert(0, str(Path(__file__).parent.parent / "trio-core" / "src"))


class StreamPipeline:
    def __init__(self, hours: float = 1):
        self.hours = hours
        self.describer = None
        self.memory = None
        self.mem_agent = None
        self.tracker = None
        self.entities_log: list[dict] = []
        self.stats = {
            "events_received": 0, "vlm_calls": 0, "events_stored": 0,
            "no_change": 0,
        }

    def _resolve_rtsp(self) -> str:
        url = os.environ.get("TRIO_CAMERA_URL",
            "rtsp://admin:test123%3F%21%27@192.168.86.45:554/h264Preview_01_main")
        try:
            from trio_core._rtsp_proxy import ensure_rtsp_url
            return ensure_rtsp_url(url)
        except Exception:
            return url.replace("192.168.86.45:554", "127.0.0.1:15554")

    def init_components(self):
        # VLM with working memory
        from cortex.describer import VLMDescriber
        self.describer = VLMDescriber()
        self.describer.load()

        # YOLO (init for stream processor)
        from cortex.detector import init_yolo
        init_yolo()

        # Memory
        from cortex.memory import AgentMemory
        self.memory = AgentMemory(MEMORY_DIR)
        from cortex.memory_agent import MemoryAgent
        self.mem_agent = MemoryAgent(self.memory)

        # Scene tracker
        from cortex.scene_tracker import SceneTracker
        self.tracker = SceneTracker(motion_threshold=0.02)

        baseline = self.memory.get_baseline(CAMERA_ID, CAMERA_NAME)
        logger.info("Components ready | Memory: %d episodes, %d obs, %d vehicles (%d regular)",
                     len(self.memory.episodic), baseline.total_observations,
                     len(baseline.known_vehicles),
                     sum(1 for v in baseline.known_vehicles if v.is_regular))

    async def register_camera(self):
        import aiosqlite
        async with aiosqlite.connect(DB_PATH) as db:
            c = await db.execute("SELECT id FROM cameras WHERE id=?", (CAMERA_ID,))
            if await c.fetchone():
                return
            now = datetime.now(timezone.utc).isoformat()
            await db.execute(
                "INSERT INTO cameras (id,name,source_url,watch_condition,intent,intent_config,enabled,created_at,metadata_json) VALUES (?,?,?,?,?,?,?,?,?)",
                (CAMERA_ID, CAMERA_NAME, "rtsp://***", "", "Home security",
                 json.dumps({"scene_type": "home", "report_type": "security"}), 1, now, "{}"))
            await db.commit()

    async def store_event(self, desc: str, jpeg: bytes, entities: dict,
                          yolo_people: int, yolo_vehicles: int,
                          change: str, severity: str) -> str:
        import aiosqlite
        now = datetime.now(timezone.utc).isoformat()
        eid = f"evt_{uuid.uuid4().hex[:12]}"
        alert = severity in ("high", "critical")

        merged = dict(entities)
        merged["yolo_people"] = yolo_people
        merged["yolo_vehicles"] = yolo_vehicles
        merged["severity"] = severity
        merged["change"] = change

        # Save frame first
        frame_rel = f"{CAMERA_ID}/{eid}.jpg"
        d = str(Path(DB_PATH).parent / "frames" / CAMERA_ID)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{eid}.jpg"), "wb") as f:
            f.write(jpeg)

        async with aiosqlite.connect(DB_PATH) as db:
            await db.execute(
                "INSERT INTO events (id,timestamp,camera_id,camera_name,description,frame_path,alert_triggered,metadata_json) VALUES (?,?,?,?,?,?,?,?)",
                (eid, now, CAMERA_ID, CAMERA_NAME, desc, frame_rel, 1 if alert else 0, json.dumps(merged)))
            await db.execute(
                "INSERT INTO metrics (id,timestamp,camera_id,metric_type,value,confidence,metadata_json) VALUES (?,?,?,?,?,?,?)",
                (f"met_{uuid.uuid4().hex[:12]}", now, CAMERA_ID, "people_count", yolo_people, 0.9,
                 json.dumps({"source": "yolo+vlm"})))
            # Update camera snapshot on disk (latest frame as thumbnail)
            snap_dir = str(Path(DB_PATH).parent / "frames" / CAMERA_ID)
            os.makedirs(snap_dir, exist_ok=True)
            with open(os.path.join(snap_dir, "latest.jpg"), "wb") as sf:
                sf.write(jpeg)
            await db.commit()
        return eid

    async def process_event(self, event):
        """Process a stream event — run VLM, memory, storage."""
        from cortex.stream import StreamEvent
        t0 = time.monotonic()
        self.stats["events_received"] += 1
        now_str = datetime.now(timezone.utc).strftime("%H:%M:%S")

        logger.info("[%s] STREAM EVENT: %d people, %d vehicles",
                     now_str, event.yolo_people, event.yolo_vehicles)

        # Run YOLO on high-res frame to get crops for fine-grained VLM description
        from cortex.detector import detect_with_crops
        loop = asyncio.get_event_loop()
        # Convert CHW float32 back to BGR uint8 for YOLO
        frame_rgb = (event.frame_chw.transpose(1, 2, 0) * 255).astype(np.uint8)
        frame_bgr = frame_rgb[:, :, ::-1].copy()
        yolo_result = await loop.run_in_executor(None, detect_with_crops, frame_bgr)
        crops = yolo_result.get("crops", [])
        # Only crop-describe people and animals (vehicles change rarely, too slow to describe every time)
        # Vehicles get described on first appearance only
        priority_crops = [c for c in crops if c["class"] in ("person", "dog", "cat")]
        # Add vehicles only if count changed from last known
        if event.yolo_vehicles != getattr(self, '_last_vehicle_count', -1):
            priority_crops.extend(c for c in crops if c["class"] not in ("person", "dog", "cat"))
            self._last_vehicle_count = event.yolo_vehicles
        logger.info("  YOLO crops: %d total, %d for VLM close-up", len(crops), len(priority_crops))
        crops = priority_crops

        # Run VLM with crop-then-describe (max_crops=2: autoresearch optimal, see exp_autoresearch_summary.md)
        def _vlm_with_crops():
            return self.describer.describe(event.frame_chw, now_str, crops=crops, max_crops=2)
        desc, entities = await loop.run_in_executor(None, _vlm_with_crops)
        entities = entities or {}
        entities["people_count"] = event.yolo_people
        self.stats["vlm_calls"] += 1
        logger.info("  VLM (%.1fs): %s", time.monotonic() - t0, desc[:120])

        # Memory agent
        mem_actions = self.mem_agent.process_observation(
            CAMERA_ID, CAMERA_NAME, entities, desc,
            {"people_count": event.yolo_people, "vehicle_count": event.yolo_vehicles})

        # Change detection
        change = self.tracker.detect_changes(entities, desc)

        # Anomaly detection
        anomaly = self.memory.assess_anomaly(CAMERA_ID, entities)

        # Decision
        severity = "info"
        event_desc = ""

        if anomaly["is_anomaly"]:
            severity = anomaly["severity"]
            event_desc = "; ".join(anomaly["anomalies"])
            logger.info("  ANOMALY [%s]: %s", severity, event_desc)

        elif change.changed:
            event_desc = change.description
            logger.info("  CHANGE: %s", event_desc)

        else:
            self.stats["no_change"] += 1
            logger.info("  No meaningful change")
            # Still save memory periodically
            if self.stats["events_received"] % 5 == 0:
                self.memory.save()
            return

        # Store
        eid = await self.store_event(desc, event.jpeg, entities,
                                      event.yolo_people, event.yolo_vehicles,
                                      event_desc, severity)
        self.stats["events_stored"] += 1
        self.memory.record_episode(CAMERA_ID, desc, entities, change.event_type, event_desc, severity)

        self.entities_log.append({
            "event_id": eid, "timestamp": datetime.now(timezone.utc).isoformat(),
            "camera_id": CAMERA_ID, "camera_name": CAMERA_NAME,
            "description": desc, "change": event_desc, "severity": severity,
            "entities": entities,
        })
        if len(self.entities_log) > 500:
            self.entities_log = self.entities_log[-500:]

        baseline = self.memory.get_baseline(CAMERA_ID)
        logger.info("  Stored %s [%s] | %d obs, %d vehicles (%d regular)",
                     eid, severity, baseline.total_observations,
                     len(baseline.known_vehicles),
                     sum(1 for v in baseline.known_vehicles if v.is_regular))

        # Periodic save + pattern detection
        if self.stats["events_stored"] % 5 == 0:
            self.memory.save()
            patterns = self.mem_agent.detect_patterns(CAMERA_ID)
            if patterns:
                logger.info("  PATTERNS (%d):", len(patterns))
                for p in patterns:
                    logger.info("    [%s] %s", p.pattern_type, p.description)

    async def run(self):
        logger.info("=" * 70)
        logger.info("  TRIO PIPELINE v4 — CONTINUOUS STREAM")
        logger.info("=" * 70)
        logger.info("  Camera: %s", CAMERA_NAME)
        logger.info("  Duration: %.1f hours", self.hours)
        logger.info("  Architecture: RTSP stream → MOG2 (1ms) → YOLO (50ms) → VLM (33s)")
        logger.info("  Advantage: catches people in <1s (vs 30s polling = 83%% miss rate)")
        logger.info("=" * 70)

        await self.register_camera()

        # Resolve RTSP
        rtsp_url = self._resolve_rtsp()
        logger.info("RTSP: %s", rtsp_url.split("@")[0] + "@***")

        # Init components
        self.init_components()

        # Start stream processor
        from cortex.stream import ContinuousStreamProcessor
        event_queue = asyncio.Queue(maxsize=10)
        stream = ContinuousStreamProcessor(
            rtsp_url=rtsp_url,
            fps=2,                      # 2fps enough to catch pedestrians, saves GPU on H.264 decode
            min_contour_area=800,       # person at distance ~1000px on 640x360
            motion_frames_required=2,   # 2 consecutive frames = real motion
        )
        await stream.start(event_queue)

        # Process events until timeout
        end_time = time.monotonic() + self.hours * 3600
        try:
            while time.monotonic() < end_time:
                try:
                    # Wait for event with timeout
                    event = await asyncio.wait_for(event_queue.get(), timeout=60)
                    await self.process_event(event)
                except asyncio.TimeoutError:
                    # No events for 60s — log status
                    if self.stats["events_received"] > 0 or stream.stats["frames_processed"] > 0:
                        logger.info("Idle 60s | stream: %d frames, %d motion, %d events | pipeline: %d stored",
                                     stream.stats["frames_processed"],
                                     stream.stats["motion_detected"],
                                     stream.stats["events_fired"],
                                     self.stats["events_stored"])
        except KeyboardInterrupt:
            pass
        finally:
            stream.stop()
            self.memory.save()
            ENTITIES_PATH.parent.mkdir(exist_ok=True)
            ENTITIES_PATH.write_text(json.dumps(self.entities_log, indent=2, ensure_ascii=False))

        # Summary
        logger.info("=" * 70)
        logger.info("  PIPELINE v4 COMPLETE")
        logger.info("=" * 70)
        logger.info("  Stream: %d frames processed, %d motion detected, %d YOLO triggers",
                     stream.stats["frames_processed"],
                     stream.stats["motion_detected"],
                     stream.stats["yolo_triggered"])
        logger.info("  Pipeline: %d events received, %d VLM calls, %d stored",
                     self.stats["events_received"],
                     self.stats["vlm_calls"],
                     self.stats["events_stored"])
        baseline = self.memory.get_baseline(CAMERA_ID)
        logger.info("  Memory: %d episodes, %d obs, %d vehicles",
                     len(self.memory.episodic), baseline.total_observations,
                     len(baseline.known_vehicles))
        logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Trio Pipeline v4 — Continuous Stream")
    parser.add_argument("--hours", type=float, default=1)
    args = parser.parse_args()
    asyncio.run(StreamPipeline(hours=args.hours).run())


if __name__ == "__main__":
    main()
