#!/usr/bin/env python3
"""Trio Pipeline v3 (SOTA) — Complete agent-memory-driven video intelligence.

Architecture:
  1. Smart Capture — Reolink motion API triggers capture (not blind polling)
  2. YOLO Detection — Accurate people/vehicle counting (~50ms)
  3. VLM Description — Semantic scene understanding with working memory (~33s)
  4. Memory Layer — 4-type agent memory (working, episodic, semantic, procedural)
  5. Change + Anomaly Detection — Only store meaningful deviations from baseline
  6. Storage — SQLite (events/metrics/frames) + KG entities + Memory files

Zero API cost. Fully local (Qwen3-VL-4B + YOLO v10n on Apple M2 Pro).

Usage:
    python pipeline.py --hours 2
    python pipeline.py --hours 8 --interval 20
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
from pathlib import Path

import numpy as np

from logging.handlers import RotatingFileHandler
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        RotatingFileHandler("/tmp/trio_pipeline.log", maxBytes=10*1024*1024, backupCount=3),
    ],
)
logger = logging.getLogger("trio.pipeline")

# ── Config ──
DB_PATH = str(Path(__file__).parent.parent / "trio-core" / "data" / "trio_console.db")
MEMORY_DIR = Path(__file__).parent / "memory_store"
ENTITIES_PATH = Path(__file__).parent / "results" / "live_entities_v3.json"

CAMERA_IP = os.environ.get("TRIO_CAMERA_IP", "192.168.86.45")
CAMERA_USER = os.environ.get("TRIO_CAMERA_USER", "admin")
CAMERA_PASS = os.environ.get("TRIO_CAMERA_PASS", "test123?!'")
CAMERA_URL = os.environ.get("TRIO_CAMERA_URL",
    "rtsp://admin:test123%3F%21%27@192.168.86.45:554/h264Preview_01_main")
CAMERA_NAME = os.environ.get("TRIO_CAMERA_NAME", "Home — Front Door")
CAMERA_ID = os.environ.get("TRIO_CAMERA_ID", "cam_home_front")

sys.path.insert(0, str(Path(__file__).parent.parent / "trio-core" / "src"))


class TrioPipeline:
    def __init__(self, hours: float = 1, base_interval: int = 30):
        self.hours = hours
        self.base_interval = base_interval

        # Components (lazy init)
        self.capture = None     # SmartCapture
        self.describer = None   # VLMDescriber
        self.memory = None      # AgentMemory
        self.mem_agent = None   # MemoryAgent (Mem0-style)
        self.tracker = None     # SceneTracker
        self.motion = None      # AdaptiveMotionDetector

        # Stats
        self.stats = {
            "cycles": 0, "motion_checks": 0, "motion_detected": 0,
            "frames_captured": 0, "yolo_detections": 0, "vlm_calls": 0,
            "events_stored": 0, "anomalies": 0,
            "skipped_no_motion": 0, "skipped_no_change": 0,
        }

    def init_all(self):
        """Initialize all pipeline components."""
        # 1. Smart Capture (Reolink motion API + RTSP)
        from cortex.capture import SmartCapture
        proxy_url = self._resolve_proxy()
        self.capture = SmartCapture(
            camera_ip=CAMERA_IP, username=CAMERA_USER, password=CAMERA_PASS,
            rtsp_url=CAMERA_URL, proxy_url=proxy_url,
        )
        logger.info("Capture ready (Reolink motion API + RTSP proxy)")

        # 2. VLM Describer (with working memory)
        from cortex.describer import VLMDescriber
        self.describer = VLMDescriber()
        self.describer.load()

        # 3. YOLO Detector
        from cortex.detector import init_yolo
        init_yolo()
        logger.info("YOLO detector ready")

        # 4. Memory System
        from cortex.memory import AgentMemory
        self.memory = AgentMemory(MEMORY_DIR)
        baseline = self.memory.get_baseline(CAMERA_ID, CAMERA_NAME)
        logger.info("Memory loaded: %d episodes, %d observations, %d known vehicles (%d regular), %d rules",
                     len(self.memory.episodic), baseline.total_observations,
                     len(baseline.known_vehicles),
                     sum(1 for v in baseline.known_vehicles if v.is_regular),
                     len(self.memory.rules))

        # 5. Scene Tracker (for entity change detection, not motion)
        from cortex.scene_tracker import SceneTracker
        self.tracker = SceneTracker(motion_threshold=0.02)

        # 6. Adaptive Motion Detector (self-calibrating via VLM feedback)
        from cortex.adaptive_motion import AdaptiveMotionDetector
        self.motion = AdaptiveMotionDetector(
            initial_threshold=0.15,    # start conservative
            calibration_cycles=8,      # first 8 cycles: always run VLM to learn
            recalibrate_every=30,      # re-check every 30 cycles
        )
        logger.info("Adaptive motion: calibrating for %d cycles (initial threshold=%.3f)",
                     self.motion.calibration_cycles, self.motion.threshold)

        # 7. Memory Agent (Mem0-style autonomous memory management)
        from cortex.memory_agent import MemoryAgent
        self.mem_agent = MemoryAgent(self.memory)

    def _resolve_proxy(self) -> str:
        try:
            from trio_core._rtsp_proxy import ensure_rtsp_url
            return ensure_rtsp_url(CAMERA_URL)
        except Exception:
            return CAMERA_URL.replace("192.168.86.45:554", "127.0.0.1:15554").replace("192.168.86.45", "127.0.0.1:15554")

    async def register_camera(self):
        import aiosqlite
        async with aiosqlite.connect(DB_PATH) as db:
            c = await db.execute("SELECT id FROM cameras WHERE id=?", (CAMERA_ID,))
            if await c.fetchone():
                return
            now = datetime.now(timezone.utc).isoformat()
            await db.execute(
                "INSERT INTO cameras (id,name,source_url,watch_condition,intent,intent_config,enabled,created_at,metadata_json) VALUES (?,?,?,?,?,?,?,?,?)",
                (CAMERA_ID, CAMERA_NAME, "rtsp://***@192.168.86.45/stream", "", "Home security",
                 json.dumps({"scene_type": "home", "report_type": "security"}), 1, now, "{}"))
            await db.commit()

    async def store_event(self, desc: str, jpeg: bytes, entities: dict,
                          yolo: dict, change: str, severity: str) -> str:
        import aiosqlite
        now = datetime.now(timezone.utc).isoformat()
        eid = f"evt_{uuid.uuid4().hex[:12]}"
        alert = severity in ("high", "critical")

        # Merge YOLO counts with VLM entities
        merged = dict(entities)
        merged["yolo_people"] = yolo.get("people_count", 0)
        merged["yolo_vehicles"] = yolo.get("vehicle_count", 0)
        merged["yolo_by_class"] = yolo.get("by_class", {})

        full_desc = f"[{severity.upper()}: {change}] {desc}"

        # Save frame BEFORE DB insert (so frame_path is set atomically)
        frame_rel = f"{CAMERA_ID}/{eid}.jpg"
        d = str(Path(DB_PATH).parent / "frames" / CAMERA_ID)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{eid}.jpg"), "wb") as f:
            f.write(jpeg)

        people = yolo.get("people_count", entities.get("people_count", 0))

        async with aiosqlite.connect(DB_PATH) as db:
            await db.execute(
                "INSERT INTO events (id,timestamp,camera_id,camera_name,description,frame_path,alert_triggered,metadata_json) VALUES (?,?,?,?,?,?,?,?)",
                (eid, now, CAMERA_ID, CAMERA_NAME, full_desc, frame_rel, 1 if alert else 0, json.dumps(merged)))
            await db.execute(
                "INSERT INTO metrics (id,timestamp,camera_id,metric_type,value,confidence,metadata_json) VALUES (?,?,?,?,?,?,?)",
                (f"met_{uuid.uuid4().hex[:12]}", now, CAMERA_ID, "people_count", people,
                 yolo.get("confidence", 0.85), json.dumps({"source": "yolo+vlm"})))
            await db.commit()  # single atomic commit

        return eid

    def adaptive_interval(self, idle_cycles: int) -> float:
        """Adjust capture interval based on activity level."""
        if idle_cycles > 30:
            return min(self.base_interval * 6, 300)   # 5 min max
        elif idle_cycles > 15:
            return self.base_interval * 3              # 90s
        elif idle_cycles > 5:
            return self.base_interval * 2              # 60s
        else:
            return self.base_interval                  # 30s

    async def run(self):
        logger.info("=" * 70)
        logger.info("  TRIO PIPELINE v3 — SOTA Agent Memory Architecture")
        logger.info("=" * 70)
        logger.info("  Camera: %s (%s)", CAMERA_NAME, CAMERA_IP)
        logger.info("  Duration: %.1f hours, base interval: %ds", self.hours, self.base_interval)
        logger.info("  Components: Reolink Motion API + YOLO v10n + Qwen3-VL-4B + 4-Layer Memory")
        logger.info("  Cost: $0 (fully local)")
        logger.info("=" * 70)

        await self.register_camera()
        self.init_all()

        end_time = time.monotonic() + self.hours * 3600
        cycle = 0
        entities_log = []

        while time.monotonic() < end_time:
            cycle += 1
            t0 = time.monotonic()
            self.stats["cycles"] += 1
            now_str = datetime.now(timezone.utc).strftime("%H:%M:%S")

            # ── Step 1: Check motion (Reolink API, ~50ms) ──
            self.stats["motion_checks"] += 1
            has_motion = await self.capture.has_motion()

            if not has_motion:
                self.stats["skipped_no_motion"] += 1
                interval = self.adaptive_interval(self.capture.idle_cycles)
                if self.capture.idle_cycles % 20 == 0:
                    logger.info("[%s] No motion (idle %d), sleeping %ds",
                                now_str, self.capture.idle_cycles, int(interval))
                await asyncio.sleep(interval)
                continue

            self.stats["motion_detected"] += 1
            logger.info("[%s] Cycle %d — MOTION DETECTED", now_str, cycle)

            # ── Step 2: Capture frame ──
            t_cap = time.monotonic()
            jpeg, frame_chw = await self.capture.capture_frame()
            cap_time = time.monotonic() - t_cap
            if jpeg is None:
                logger.warning("  Capture failed (%.1fs)", cap_time)
                await asyncio.sleep(self.base_interval)
                continue
            self.stats["frames_captured"] += 1
            logger.info("  Captured %dKB (%.1fs)", len(jpeg)//1024, cap_time)

            # ── Step 3: YOLO-based motion gate (50ms, not pixel diff) ──
            # YOLO is immune to sunlight/shadow/leaves — only detects real objects
            frame_bgr = (frame_chw.transpose(1, 2, 0) * 255).astype(np.uint8)[:, :, ::-1].copy()
            from cortex.detector import detect
            loop = asyncio.get_event_loop()
            yolo_result = await loop.run_in_executor(None, detect, frame_bgr)
            self.stats["yolo_detections"] += 1

            # Compare YOLO counts with stable baseline (not just previous frame)
            # YOLO has detection noise — same parked car can flicker 1↔2 between frames
            # Use a stability window: only trigger if count differs from the STABLE count
            curr_people = yolo_result["people_count"]
            curr_vehicles = yolo_result["vehicle_count"]

            if not hasattr(self, '_yolo_history'):
                self._yolo_history = []
                self._yolo_stable = (-1, -1)  # (people, vehicles) stable baseline

            self._yolo_history.append((curr_people, curr_vehicles))
            if len(self._yolo_history) > 5:
                self._yolo_history = self._yolo_history[-5:]

            # Stable = most common count in last 3 frames
            if len(self._yolo_history) >= 3:
                from collections import Counter
                recent = self._yolo_history[-3:]
                most_common = Counter(recent).most_common(1)[0][0]
                if most_common != self._yolo_stable:
                    # Stable baseline changed — this is a REAL change
                    old_stable = self._yolo_stable
                    self._yolo_stable = most_common
                    logger.info("  YOLO CHANGE: %d→%d people, %d→%d vehicles (stable shift)",
                                old_stable[0], most_common[0], old_stable[1], most_common[1])
                else:
                    # Same stable count — skip VLM
                    self.stats["skipped_no_motion"] += 1
                    interval = self.adaptive_interval(self.capture.idle_cycles)
                    if self.stats["cycles"] % 10 == 0:
                        logger.info("  YOLO stable (%dp, %dv) — skip VLM, sleep %ds",
                                    curr_people, curr_vehicles, int(interval))
                    await asyncio.sleep(interval)
                    continue
            else:
                # Not enough history yet — run VLM
                logger.info("  YOLO: %dp, %dv (building baseline, %d/3 frames)",
                            curr_people, curr_vehicles, len(self._yolo_history))

            # ── Step 4: VLM Description + Entity Extraction (~33s, run in executor) ──
            desc, entities = await loop.run_in_executor(
                None, self.describer.describe, frame_chw, now_str)
            entities = entities or {}
            self.stats["vlm_calls"] += 1

            # Override people_count with YOLO (more accurate)
            entities["people_count"] = yolo_result["people_count"]
            logger.info("  VLM: %s", desc[:100])

            # ── Step 6: Memory Agent — autonomous ADD/UPDATE/DELETE/NOOP ──
            mem_actions = self.mem_agent.process_observation(
                CAMERA_ID, CAMERA_NAME, entities, desc, yolo_result)
            meaningful_actions = [a for a in mem_actions if a.action != "NOOP"]

            # ── Step 7: Change Detection (current vs previous) ──
            change = self.tracker.detect_changes(entities, desc)

            # Feed VLM judgment back to adaptive motion detector
            self.motion.record_vlm_feedback(change.changed)

            # ── Step 8: Anomaly Assessment (current vs baseline) ──
            anomaly = self.memory.assess_anomaly(CAMERA_ID, entities)

            # ── Step 9: Decision — store or skip ──
            should_store = False
            severity = "info"
            event_desc = ""

            if anomaly["is_anomaly"]:
                should_store = True
                severity = anomaly["severity"]
                event_desc = "; ".join(anomaly["anomalies"])
                self.stats["anomalies"] += 1
                logger.info("  ANOMALY [%s]: %s", severity, event_desc)

            elif change.changed:
                should_store = True
                event_desc = change.description
                logger.info("  CHANGE: %s", event_desc)

            else:
                self.stats["skipped_no_change"] += 1
                elapsed = time.monotonic() - t0
                logger.info("  No meaningful change (%.1fs)", elapsed)
                # Still save memory periodically even when no events stored
                if cycle % 10 == 0:
                    self.memory.save()
                    logger.info("  Memory saved (periodic)")
                await asyncio.sleep(max(1, self.base_interval - elapsed))
                continue

            # ── Step 10: Store event + update memory ──
            eid = await self.store_event(desc, jpeg, entities, yolo_result, event_desc, severity)
            self.stats["events_stored"] += 1

            # Episodic memory
            self.memory.record_episode(CAMERA_ID, desc, entities, change.event_type, event_desc, severity)

            # KG entities log
            entities_log.append({
                "event_id": eid, "timestamp": datetime.now(timezone.utc).isoformat(),
                "camera_id": CAMERA_ID, "camera_name": CAMERA_NAME,
                "description": desc, "change": event_desc, "severity": severity,
                "entities": entities, "yolo": yolo_result,
            })

            # Cap entities log (C1 fix: prevent memory leak)
            if len(entities_log) > 500:
                entities_log = entities_log[-500:]

            baseline = self.memory.get_baseline(CAMERA_ID)
            logger.info("  Stored %s [%s] | memory: %d obs, %d known vehicles (%d regular)",
                        eid, severity, baseline.total_observations,
                        len(baseline.known_vehicles),
                        sum(1 for v in baseline.known_vehicles if v.is_regular))

            # Save + detect patterns periodically
            if cycle % 10 == 0:
                self.memory.save()

                # Pattern detection across episodes
                patterns = self.mem_agent.detect_patterns(CAMERA_ID)
                if patterns:
                    logger.info("  PATTERNS DETECTED (%d):", len(patterns))
                    for p in patterns:
                        logger.info("    [%s] %s (confidence=%.0f%%)",
                                    p.pattern_type, p.description, p.confidence * 100)
                ENTITIES_PATH.parent.mkdir(exist_ok=True)
                ENTITIES_PATH.write_text(json.dumps(entities_log, indent=2, ensure_ascii=False))

            elapsed = time.monotonic() - t0
            await asyncio.sleep(max(1, self.base_interval - elapsed))

        # ── Final save ──
        self.memory.save()
        ENTITIES_PATH.parent.mkdir(exist_ok=True)
        ENTITIES_PATH.write_text(json.dumps(entities_log, indent=2, ensure_ascii=False))

        # ── Summary ──
        logger.info("=" * 70)
        logger.info("  PIPELINE COMPLETE — SUMMARY")
        logger.info("=" * 70)
        logger.info("  Duration: %.1f hours", self.hours)
        logger.info("  Cycles: %d", self.stats["cycles"])
        logger.info("  Motion checks: %d (API)", self.stats["motion_checks"])
        logger.info("  Motion detected: %d", self.stats["motion_detected"])
        logger.info("  Frames captured: %d", self.stats["frames_captured"])
        logger.info("  YOLO detections: %d", self.stats["yolo_detections"])
        logger.info("  VLM calls: %d", self.stats["vlm_calls"])
        logger.info("  Events stored: %d (meaningful only)", self.stats["events_stored"])
        logger.info("  Anomalies: %d", self.stats["anomalies"])
        logger.info("  Skipped (no motion): %d", self.stats["skipped_no_motion"])
        logger.info("  Skipped (no change): %d", self.stats["skipped_no_change"])

        total = self.stats["cycles"]
        vlm = self.stats["vlm_calls"]
        logger.info("  Compute saved: %d%% (VLM calls vs total cycles)", round((1 - vlm / max(total, 1)) * 100))

        baseline = self.memory.get_baseline(CAMERA_ID)
        logger.info("  Semantic memory: %d observations, %d vehicles (%d regular)",
                     baseline.total_observations, len(baseline.known_vehicles),
                     sum(1 for v in baseline.known_vehicles if v.is_regular))
        logger.info("  Episodic memory: %d episodes", len(self.memory.episodic))
        logger.info("  Procedural rules: %d", len(self.memory.rules))
        logger.info("  Adaptive motion: %s", self.motion.stats)
        logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Trio Pipeline v3 — SOTA Agent Memory")
    parser.add_argument("--hours", type=float, default=1, help="Duration in hours")
    parser.add_argument("--interval", type=int, default=30, help="Base capture interval (seconds)")
    args = parser.parse_args()

    pipeline = TrioPipeline(hours=args.hours, base_interval=args.interval)
    asyncio.run(pipeline.run())


if __name__ == "__main__":
    main()
