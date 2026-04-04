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

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("trio.pipeline")

DB_PATH = os.environ.get(
    "TRIO_DB_PATH",
    str(Path(__file__).parent.parent / "trio-core" / "data" / "trio_console.db"),
)


INFERENCE_URL = os.environ.get("TRIO_INFERENCE_URL", "")
VJEPA_PUBLIC_BASE_URL = "https://dl.fbaipublicfiles.com/vjepa2"
VJEPA_HUB_CACHE_DIRNAME = "facebookresearch_vjepa2_main"
VJEPA_REPO = "facebookresearch/vjepa2"
VJEPA_MODEL = "vjepa2_1_vit_base_384"


def _patch_cached_vjepa_hub_base_url(hub_root: Path | None = None) -> bool:
    """Rewrite broken localhost checkpoint URLs in the cached torch-hub V-JEPA source."""
    if hub_root is None:
        import torch

        hub_root = Path(torch.hub.get_dir())

    backbones_path = hub_root / VJEPA_HUB_CACHE_DIRNAME / "src" / "hub" / "backbones.py"
    if not backbones_path.exists():
        return False

    text = backbones_path.read_text()
    broken = 'VJEPA_BASE_URL = "http://localhost:8300"'
    fixed = f'VJEPA_BASE_URL = "{VJEPA_PUBLIC_BASE_URL}"'
    if broken not in text:
        return False

    backbones_path.write_text(text.replace(broken, fixed))
    return True


def _load_vjepa2_from_torch_hub(hub_root: Path | None = None):
    """Load V-JEPA from torch hub, patching the cached repo before retrying local load."""
    torch_module = globals().get("torch")
    if torch_module is None:
        import torch as torch_module

    if hub_root is None:
        hub_root = Path(torch_module.hub.get_dir())

    local_repo_path = str(hub_root / VJEPA_HUB_CACHE_DIRNAME)
    backbones_path = hub_root / VJEPA_HUB_CACHE_DIRNAME / "src" / "hub" / "backbones.py"
    _patch_cached_vjepa_hub_base_url(hub_root)

    # Try loading from cached local copy first
    if backbones_path.exists():
        try:
            return torch_module.hub.load(local_repo_path, VJEPA_MODEL, source="local")
        except Exception:
            pass

    # Download from GitHub if not cached
    try:
        torch_module.hub.load(VJEPA_REPO, VJEPA_MODEL, force_reload=False)
    except Exception:
        pass

    # Retry from local cache after download + patch
    _patch_cached_vjepa_hub_base_url(hub_root)
    return torch_module.hub.load(local_repo_path, VJEPA_MODEL, source="local")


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
        self.world_model = None
        self.db = None  # TrioDB instance
        self.vjepa_encoder = None
        self.vjepa_transform = None
        self.vjepa_history = []  # list of (timestamp, vector) tuples
        self.vjepa_frame_buffer = []  # ring buffer of last 16 transformed frames
        self.vjepa_last_vector = None  # last scene vector for change detection
        self._vjepa_ema = None  # EMA-smoothed prediction vector
        self.stats = {
            "frames": 0,
            "events_stored": 0,
            "vlm_calls": 0,
            "insights_generated": 0,
        }

    # ── Layer 0: Init ──

    def init_components(self):
        """Initialize cognitive components (memory only — models are in trio-core server)."""
        from cortex.memory import AgentMemory
        from cortex.memory_agent import MemoryAgent
        from cortex.scene_tracker import SceneTracker
        from cortex.entity_tracker import EntityTracker
        from cortex.synthesis import SynthesisEngine
        from cortex.world_model import WorldModel
        from cortex.db import TrioDB

        self.db = TrioDB(DB_PATH)

        mem_dir = str(Path(__file__).parent / "memory_store")
        self.memory = AgentMemory(mem_dir)
        self.mem_agent = MemoryAgent(self.memory)
        self.tracker = SceneTracker()
        self.entity_tracker = EntityTracker(mem_dir, db=self.db)

        # Synthesis engine (baseline + dwell + patterns + insights)
        self.synthesis = SynthesisEngine(DB_PATH, mem_dir)
        self.synthesis.load()

        # World model (scene profile + entity type anomaly detection + semantic retrieval)
        self.world_model = WorldModel()
        self.world_model.load_profiles(str(Path(mem_dir) / "scene_profiles.json"))
        # V-JEPA history for world model loaded from DB via self.db (not JSON)

        # V-JEPA 2 — connect to shared encoding service (or load locally as fallback)
        self._vjepa_url = os.environ.get("VJEPA_URL", "")
        self._vjepa_resolution = 512 if "home" in self.camera_id else 384
        try:
            if self._vjepa_url:
                # Shared service mode — no local model, just HTTP client
                import httpx

                resp = httpx.get(f"{self._vjepa_url}/health", timeout=5)
                if resp.status_code == 200:
                    self.vjepa_encoder = True  # sentinel — service available
                    logger.info(
                        "V-JEPA via shared service: %s (resolution: %d)",
                        self._vjepa_url,
                        self._vjepa_resolution,
                    )
                else:
                    raise ConnectionError(
                        f"V-JEPA service unhealthy: {resp.status_code}"
                    )
            else:
                # Local model fallback (dev mode)
                import torch
                from torchvision import transforms

                if torch.backends.mps.is_available():
                    _device = "mps"
                elif torch.cuda.is_available():
                    _device = "cuda"
                else:
                    _device = "cpu"
                self._vjepa_device = _device
                encoder, _predictor = _load_vjepa2_from_torch_hub()
                self.vjepa_encoder = encoder.to(_device).eval()
                self.vjepa_transform = transforms.Compose(
                    [
                        transforms.ToPILImage(),
                        transforms.Resize(
                            (self._vjepa_resolution, self._vjepa_resolution)
                        ),
                        transforms.ToTensor(),
                        transforms.Normalize(
                            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                        ),
                    ]
                )
                logger.info(
                    "V-JEPA local encoder loaded (87M params, %s, %dpx)",
                    _device,
                    self._vjepa_resolution,
                )

            # Load saved vector history from DB
            if self.db:
                db_vecs = self.db.get_vjepa_vectors(self.camera_id, limit=100)
                self.vjepa_history = [(ts, vec.tolist()) for ts, vec in db_vecs]
            if self.db:
                self._vjepa_familiarity = self.db.load_state(
                    self.camera_id, "vjepa_familiarity", 0.0
                )
                if self.vjepa_history:
                    self.vjepa_last_vector = np.array(
                        self.vjepa_history[-1][1], dtype=np.float32
                    )
            logger.info(
                "V-JEPA ready — %d vectors, familiarity=%.3f",
                len(self.vjepa_history),
                getattr(self, "_vjepa_familiarity", 0.0),
            )
        except Exception as e:
            logger.warning("V-JEPA not available: %s", e)
            self.vjepa_encoder = None

        baseline = self.memory.get_baseline(self.camera_id, self.camera_name)
        logger.info(
            "Components ready (inference via %s) | Memory: %d episodes, %d obs, %d vehicles (%d regular)",
            INFERENCE_URL,
            len(self.memory.episodic),
            baseline.total_observations,
            len(baseline.known_vehicles),
            sum(1 for v in baseline.known_vehicles if v.is_regular),
        )

    # ── Layer 1: Detect (YOLO — local in cortex) ──

    _yolo = None

    def detect(self, frame_bgr: np.ndarray) -> dict:
        # Try remote trio-core YOLO first, fall back to local model
        if INFERENCE_URL:
            try:
                from cortex.vlm_client import detect_objects

                _, jpeg_buf = cv2.imencode(
                    ".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85]
                )
                b64 = base64.b64encode(jpeg_buf.tobytes()).decode()
                result = detect_objects(b64)
                by_class = result.get("by_class", {})
                people = result.get("people_count", by_class.get("person", 0))
                vehicles = result.get(
                    "vehicle_count",
                    sum(
                        by_class.get(c, 0)
                        for c in ("car", "truck", "bus", "motorcycle", "bicycle")
                    ),
                )
                return {
                    "people_count": people,
                    "vehicle_count": vehicles,
                    "by_class": by_class,
                    "crops_b64": result.get("crops_b64", result.get("crops", [])),
                }
            except Exception as e:
                logger.warning("Remote YOLO failed, trying local: %s", e)

        # Local YOLO fallback
        if UnifiedPipeline._yolo is None:
            from cortex.counter import PeopleCounter

            model_path = os.environ.get("TRIO_YOLO_MODEL")
            if not model_path:
                for candidate in [
                    Path(__file__).parent
                    / "models"
                    / "yolov10n"
                    / "onnx"
                    / "model.onnx",
                    Path(__file__).parent.parent
                    / "trio-core"
                    / "models"
                    / "yolov10n"
                    / "onnx"
                    / "model.onnx",
                    Path(__file__).parent.parent
                    / "trio-edge"
                    / "models"
                    / "yolov10n"
                    / "onnx"
                    / "model.onnx",
                ]:
                    if candidate.exists():
                        model_path = str(candidate)
                        break
            if model_path:
                UnifiedPipeline._yolo = PeopleCounter(
                    model_path=model_path,
                    tiled=True,
                    confidence=0.25,
                    correction_factor=1.6,
                )
                logger.info("YOLO loaded: %s", model_path)
            else:
                if self.stats["frames"] <= 1:
                    logger.warning(
                        "YOLO model not found and no remote inference — detection disabled"
                    )
                return {
                    "people_count": 0,
                    "vehicle_count": 0,
                    "by_class": {},
                    "crops_b64": [],
                }
        try:
            result = UnifiedPipeline._yolo.process(frame_bgr)
            by_class = result.by_class or {}
            people = by_class.get("person", 0)
            vehicles = sum(
                by_class.get(c, 0)
                for c in ("car", "truck", "bus", "motorcycle", "bicycle")
            )
            crops = [
                {
                    "bbox": list(c.bbox),
                    "class": c.class_name,
                    "confidence": round(c.confidence, 2),
                }
                for c in result.new_crops
            ]
            return {
                "people_count": people,
                "vehicle_count": vehicles,
                "by_class": by_class,
                "crops_b64": crops,
            }
        except Exception as e:
            logger.warning("YOLO detect failed: %s", e)
            return {
                "people_count": 0,
                "vehicle_count": 0,
                "by_class": {},
                "crops_b64": [],
            }

    # ── Layer 2: Describe (VLM via OpenAI-compatible API) ──

    def describe(
        self, frame_bgr: np.ndarray, crops: list, context: str
    ) -> tuple[str, dict]:
        from cortex.vlm_client import describe_frame

        _, jpeg_buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        b64 = base64.b64encode(jpeg_buf.tobytes()).decode()

        # Build scene prompt with context (known scene state, weather, time)
        if "KNOWN SCENE:" in context:
            prompt = (
                "You are an experienced security guard who knows this location well. "
                f"Context: {context}\n\n"
                "Report ONLY what is NEW or DIFFERENT from the known state. "
                "Be specific: identify people (age, clothing, what they're carrying), "
                "vehicles (make, color, company logos like Amazon/FedEx/UPS), "
                "and actions (delivering package, walking dog, getting in car). "
                "If nothing has changed, say 'No change from normal state.'\n\n"
                "Format: EVENT: [what happened] | WHO: [description] | DETAIL: [specifics]"
            )
        else:
            prompt = (
                "Analyze this security camera frame. "
                "Identify all people (age, gender, clothing, items carried, action) "
                "and vehicles (type, color, make/model). "
                "Format: EVENT: [what happened] | WHO: [description] | DETAIL: [specifics]"
            )

        try:
            result = describe_frame(b64, prompt)
            text = result.get("text", "")
            if "ERROR" in text:
                logger.warning("VLM describe error: %s", text)
                return "", {}
            # Parse entities from VLM text (best-effort JSON extraction)
            entities = self._parse_vlm_entities(text)
            return text, entities
        except Exception as e:
            logger.warning("VLM describe failed: %s", e)
            return "", {}

    def _parse_vlm_entities(self, text: str) -> dict:
        """Extract structured entities from VLM text output."""
        import json as _json
        import re

        entities = {}
        # Try JSON extraction
        json_match = re.search(r'\{[^{}]*"people_count".*?\}', text, re.DOTALL)
        if json_match:
            try:
                entities = _json.loads(json_match.group())
            except _json.JSONDecodeError:
                pass
        # Fallback: extract counts from text
        if "people_count" not in entities:
            m = re.search(r"(\d+)\s*(?:people|person|pedestrian)", text, re.I)
            if m:
                entities["people_count"] = int(m.group(1))
            m = re.search(r"(\d+)\s*(?:vehicle|car|truck|suv)", text, re.I)
            if m:
                entities["vehicle_count"] = int(m.group(1))
        return entities

    # ── Layer 3: Remember (4-layer memory) ──

    def remember(self, entities: dict, desc: str, people: int, vehicles: int):
        # Enrich context with scene-level understanding from VLM
        context = {"people_count": people, "vehicle_count": vehicles}
        for key in ("scene_type", "activity_level", "mood"):
            if entities.get(key):
                context[key] = entities[key]
        mem_actions = self.mem_agent.process_observation(
            self.camera_id, self.camera_name, entities, desc, context
        )
        logger.info(
            "  Memory: %d actions (%s)",
            len(mem_actions),
            ", ".join(
                f"{getattr(a, 'action', '?')}:{getattr(a, 'target', '')}"
                for a in mem_actions[:5]
            ),
        )
        return mem_actions

    # ── Layer 4: Assess (anomaly + change) ──

    def assess(self, entities: dict, desc: str) -> tuple[str, str]:
        change = self.tracker.detect_changes(entities, desc)
        anomaly = self.memory.assess_anomaly(self.camera_id, entities)
        severity = (
            anomaly.get("severity", "info") if isinstance(anomaly, dict) else "info"
        )
        change_detail = (
            anomaly.get("anomalies", []) if isinstance(anomaly, dict) else []
        )
        change_type = (
            change.get("change_type", "none")
            if isinstance(change, dict)
            else getattr(change, "change_type", "none")
        )
        change_str = "; ".join(change_detail) if change_detail else change_type

        if severity in ("high", "critical"):
            logger.info("  ANOMALY [%s]: %s", severity, change_str[:100])

        return change_str, severity

    # ── Layer 5: Store (SQLite + disk) ──

    async def store(
        self,
        desc: str,
        jpeg: bytes,
        entities: dict,
        people: int,
        vehicles: int,
        change: str,
        severity: str,
        frame_bgr: np.ndarray = None,
    ):
        # Skip storing events with empty/meaningless descriptions
        if not desc or len(desc.strip()) < 30:
            logger.warning(
                "Skipping event store: description too short (%d chars)",
                len(desc.strip()) if desc else 0,
            )
            return
        # Skip "No change" events — V-JEPA was more sensitive than VLM, that's fine
        desc_low = desc.strip().lower()
        if "no change" in desc_low and len(desc_low) < 80:
            logger.debug(
                "Skipping 'No change' event — V-JEPA triggered but VLM found nothing new"
            )
            return

        # Dedup: skip if VLM produced essentially the same description as last time
        # Compare first 100 chars (VLM often rephrases same scene slightly differently)
        desc_key = desc_low[:100]
        last_key = (
            self._last_vlm_description[:100].lower()
            if self._last_vlm_description
            else ""
        )
        if (
            desc_key
            and last_key
            and desc_key == last_key
            and people == self._last_counts[0]
        ):
            logger.info("Skipping duplicate observation — same scene as last VLM call")
            return
        self._last_vlm_description = desc.strip()

        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        eid = f"obs_{uuid.uuid4().hex[:12]}"

        # Save frame to local disk (relative to cortex dir, works on any machine)
        frame_dir = os.path.join(
            os.path.dirname(__file__), "data", "frames", self.camera_id
        )
        os.makedirs(frame_dir, exist_ok=True)
        frame_path = os.path.join(frame_dir, f"{eid}.jpg")
        try:
            with open(frame_path, "wb") as f:
                f.write(jpeg)
            with open(os.path.join(frame_dir, "latest.jpg"), "wb") as f:
                f.write(jpeg)
        except OSError:
            pass  # disk write optional
        frame_rel = f"{self.camera_id}/{eid}.jpg"

        # Build entities_json
        ent_data = {}
        if entities.get("persons"):
            ent_data["persons"] = entities["persons"]
        if entities.get("vehicles"):
            ent_data["vehicles"] = entities["vehicles"]
        if entities.get("tracked_entities"):
            ent_data["tracked"] = entities["tracked_entities"]

        # Build context_json — use rich context from build_context()
        from cortex.context import build_context

        try:
            full_ctx = build_context(self.camera_id, self.camera_name)
            ctx_data = {}
            temporal = full_ctx.get("temporal", {})
            if temporal.get("local_time"):
                ctx_data["local_time"] = temporal["local_time"]
                ctx_data["hour"] = temporal.get("hour")
                ctx_data["is_daytime"] = temporal.get("is_daytime")
            weather = full_ctx.get("weather", {})
            if weather.get("condition"):
                ctx_data["weather"] = (
                    f"{weather['condition']}, {weather.get('temp_c', '?')}°C"
                )
                ctx_data["weather_detail"] = weather
            scene = full_ctx.get("scene", {})
            if scene.get("type"):
                ctx_data["scene_type"] = scene["type"]
                ctx_data["location"] = scene.get("location", "")
        except Exception:
            ctx_data = {}

        # Get trigger reason from pipeline metrics
        trigger = change or ""

        # Lock scene_type to dominant type when well-known (prevents VLM misclassification)
        scene_type = entities.get("scene_type", "")
        familiarity = getattr(self, "_vjepa_familiarity", 0.0)
        if familiarity > 0.95:
            baseline = self.memory.get_baseline(self.camera_id, self.camera_name)
            if baseline.learned_scene_type:
                scene_type = baseline.learned_scene_type

        # LPR + Face detection BEFORE saving (so entities_json is complete in one write)
        # Use frame_bgr directly from pipeline (same resolution as YOLO — no bbox scaling needed)
        yolo_dets = entities.get("_yolo_detections", [])
        frame_for_analysis = frame_bgr
        if frame_for_analysis is None and jpeg and len(jpeg) > 100:
            try:
                frame_for_analysis = cv2.imdecode(
                    np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR
                )
            except Exception:
                pass
        if frame_for_analysis is not None and yolo_dets:
            ah, aw = frame_for_analysis.shape[:2]
            logger.info(
                "  LPR/face check: %d dets, frame %dx%d", len(yolo_dets), aw, ah
            )

            # LPR
            if vehicles > 0 and frame_for_analysis is not None:
                try:
                    from cortex.lpr import detect_plates_from_yolo

                    logger.info(
                        "  Running LPR on %d dets, frame %dx%d",
                        len(yolo_dets),
                        frame_for_analysis.shape[1],
                        frame_for_analysis.shape[0],
                    )
                    plates = detect_plates_from_yolo(frame_for_analysis, yolo_dets)
                    if plates:
                        ent_data["plates"] = list(plates.values())
                        for plate in plates.values():
                            logger.info("  LPR: %s", plate)
                except Exception as e:
                    logger.warning("LPR error: %s", e)

            # Face detection
            if people > 0 and frame_for_analysis is not None:
                try:
                    from cortex.face_recognition import (
                        detect_faces_from_person_crops,
                        match_face,
                    )

                    faces = detect_faces_from_person_crops(
                        frame_for_analysis, yolo_dets
                    )
                    if faces:
                        face_info = []
                        for face in faces:
                            info = {"confidence": face["confidence"]}
                            if face.get("age"):
                                info["age"] = face["age"]
                            if face.get("gender"):
                                info["gender"] = face["gender"]
                            if "embedding" in face:
                                match = match_face(
                                    face["embedding"], camera_id=self.camera_id
                                )
                                if match:
                                    info["name"] = match["name"]
                                    info["similarity"] = match["similarity"]
                                    logger.info(
                                        "  Face match: %s (%.2f)",
                                        match["name"],
                                        match["similarity"],
                                    )
                            face_info.append(info)
                        if face_info:
                            ent_data["faces"] = face_info
                            logger.info("  Faces detected: %d", len(face_info))
                except Exception as e:
                    logger.warning("Face detection error: %s", e)

        # Write unified observation via TrioDB (with complete ent_data including plates/faces)
        if self.db:
            self.db.save_observation(
                obs_id=eid,
                timestamp=now_iso,
                camera_id=self.camera_id,
                description=desc,
                scene_type=scene_type,
                activity_level=entities.get("activity_level", ""),
                people_count=people,
                vehicle_count=vehicles,
                trigger_reason=trigger,
                vjepa_change_score=getattr(self, "_vjepa_last_change", 0.0),
                severity=severity,
                frame_path=frame_rel,
                entities_json=json.dumps(ent_data),
                context_json=json.dumps(ctx_data),
                hour=now.hour,
                dow=now.weekday(),
            )

        self.stats["events_stored"] += 1
        logger.info(
            "  Stored %s [%s] | %d total", eid, severity, self.stats["events_stored"]
        )

        # ── Alert rule evaluation (fire-and-forget to avoid blocking ingest) ──
        asyncio.create_task(self._evaluate_alert_rules_async(eid, desc, jpeg))

        # Save memory every event (pipelines are lightweight now, disk writes are cheap)
        if self.stats["events_stored"] % 2 == 0 or self.stats["events_stored"] <= 5:
            self.memory.save()
            patterns = self.mem_agent.detect_patterns(self.camera_id)
            if patterns:
                logger.info("  PATTERNS (%d):", len(patterns))
                for p in patterns:
                    logger.info(
                        "    [%s] %s",
                        getattr(
                            p,
                            "type",
                            p.get("type", "?") if isinstance(p, dict) else "?",
                        ),
                        getattr(
                            p,
                            "description",
                            p.get("description", "") if isinstance(p, dict) else str(p),
                        ),
                    )

    # ── Alert rule evaluation (called after store) ──

    async def _evaluate_alert_rules_async(
        self, event_id: str, description: str, jpeg: bytes
    ):
        """Wrapper to run sync alert evaluation in a thread, without blocking store()."""
        try:
            await asyncio.to_thread(
                self._evaluate_alert_rules, event_id, description, jpeg
            )
        except Exception as e:
            logger.warning("Alert rule evaluation error (non-fatal): %s", e)

    def _evaluate_alert_rules(self, event_id: str, description: str, jpeg: bytes):
        """Check event against enabled alert rules and send notifications."""
        if not self.db:
            return
        from cortex.rule_evaluator import evaluate_rule
        from cortex.notifier import send_notification, is_channel_configured

        rules = self.db.list_enabled_alert_rules(camera_id=self.camera_id)
        if not rules:
            return

        for rule in rules:
            rule_id = rule["id"]
            cooldown = rule.get("cooldown_s", 60)

            # Cooldown check
            if cooldown > 0:
                recent = self.db.get_recent_alert_count(rule_id, cooldown)
                if recent > 0:
                    logger.debug(
                        "  Rule %s in cooldown (%d recent triggers)", rule_id, recent
                    )
                    continue

            # Evaluate condition
            if not evaluate_rule(rule["condition"], description):
                continue

            logger.info("  ALERT RULE MATCH: %s (%s)", rule["name"], rule_id)

            # Send notifications for each configured channel
            channels = rule.get("channels", [])
            if not channels:
                logger.debug(
                    "  Rule %s has no channels configured, skipping notification",
                    rule_id,
                )
                continue

            for channel in channels:
                if not is_channel_configured(channel, db=self.db):
                    logger.debug("  Channel %s not configured, skipping", channel)
                    status = "skipped"
                else:
                    ok = send_notification(
                        channel=channel,
                        rule_name=rule["name"],
                        event_desc=description,
                        camera_name=self.camera_name,
                        image_bytes=jpeg,
                        db=self.db,
                    )
                    status = "sent" if ok else "failed"

                # Record in alert_history
                self.db.insert_alert_history(rule_id, event_id, channel, status)

    # ── Full pipeline: frame → detect → (changed?) → describe → remember → assess → store ──

    _last_counts: tuple[int, int] = (-1, -1)
    _unchanged_streak: int = 0
    _force_vlm_every: int = 30  # initial force interval (frames)
    _force_vlm_min: int = 30  # minimum refresh interval
    _force_vlm_max: int = 300  # maximum refresh interval (~5 min at 1fps)
    _yolo_change_threshold: int = 3  # minimum count change to trigger VLM
    _last_vlm_description: str = ""  # track last VLM output for dedup
    _vjepa_change_threshold: float = (
        0.015  # cosine distance threshold for "scene changed"
    )
    _vjepa_anomaly_threshold: float = 0.05  # cosine distance from baseline = anomaly

    def _vjepa_encode(self, frame_bgr: np.ndarray):
        """Add frame to V-JEPA buffer and return scene vector if buffer full.

        Uses shared V-JEPA service (VJEPA_URL) if available, else local encoder.
        """
        if self.vjepa_encoder is None:
            return None

        # Encode frame to JPEG for buffer
        _, jpeg_buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        self.vjepa_frame_buffer.append(jpeg_buf.tobytes())
        if len(self.vjepa_frame_buffer) > 16:
            self.vjepa_frame_buffer = self.vjepa_frame_buffer[-16:]

        if len(self.vjepa_frame_buffer) < 16:
            return None

        if self._vjepa_url:
            # Shared service mode — POST frames to V-JEPA service
            import httpx

            frames_b64 = [base64.b64encode(f).decode() for f in self.vjepa_frame_buffer]
            try:
                resp = httpx.post(
                    f"{self._vjepa_url}/api/vjepa/encode",
                    json={
                        "frames_b64": frames_b64,
                        "resolution": self._vjepa_resolution,
                    },
                    timeout=30,
                )
                resp.raise_for_status()
                data = resp.json()
                return np.array(data["vector"], dtype=np.float32)
            except Exception as e:
                logger.warning("V-JEPA service call failed: %s", e)
                return None
        else:
            # Local encoder fallback
            import torch

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            t = self.vjepa_transform(frame_rgb)
            # Rebuild tensor buffer from last frame (local mode keeps tensor buffer)
            if not hasattr(self, "_vjepa_tensor_buffer"):
                self._vjepa_tensor_buffer = []
            self._vjepa_tensor_buffer.append(t)
            if len(self._vjepa_tensor_buffer) > 16:
                self._vjepa_tensor_buffer = self._vjepa_tensor_buffer[-16:]
            if len(self._vjepa_tensor_buffer) < 16:
                return None
            video = (
                torch.stack(self._vjepa_tensor_buffer, dim=1)
                .unsqueeze(0)
                .to(self._vjepa_device)
            )
            with torch.no_grad():
                feat = self.vjepa_encoder(video)
            return feat.mean(dim=1).squeeze(0).cpu().numpy()

    async def process_frame(
        self, frame_bgr: np.ndarray, jpeg: bytes, temporal_context: str = ""
    ):
        """Run the full cognitive pipeline on a single frame.

        Architecture:
          1. YOLO (100ms) — object detection, every frame
          2. V-JEPA 2 (1.2s) — scene change detection via latent vectors
          3. VLM (19s) — only when V-JEPA detects significant change OR YOLO counts change
          4. Memory + Synthesis + World Model — downstream intelligence

        This saves ~80% of VLM calls by using V-JEPA 2 as a smart gate.
        """
        from cortex.metrics import get_metrics

        m = get_metrics(self.camera_id)

        self.stats["frames"] += 1
        m.increment("frames_processed")
        t0 = time.time()
        now_str = datetime.now().strftime("%H:%M:%S")

        # Layer 1: Detect (cheap — YOLO via trio-core API, ~100ms)
        # Run in thread to avoid blocking the event loop (self-HTTP deadlock)
        with m.measure("yolo"):
            yolo = await asyncio.to_thread(self.detect, frame_bgr)
        people = yolo["people_count"]
        vehicles = yolo["vehicle_count"]
        current = (people, vehicles)
        m.record_gauge("yolo.people", people)
        m.record_gauge("yolo.vehicles", vehicles)
        m.record_gauge("yolo.detections", people + vehicles)

        # Layer 1b: V-JEPA 2 scene change detection (1.2s)
        vjepa_changed = False
        vjepa_anomaly = False
        vjepa_score = 0.0
        if self.vjepa_encoder is not None:
            with m.measure("vjepa"):
                try:
                    scene_vec = self._vjepa_encode(frame_bgr)
                    if scene_vec is not None:
                        import numpy as np

                        curr = (
                            scene_vec
                            if isinstance(scene_vec, np.ndarray)
                            else scene_vec.numpy()
                        )

                        # --- Temporal Prediction (EMA-based) ---
                        # EMA predicted vector = what the scene "should" look like
                        # based on recent dynamics. Anomaly = actual ≠ predicted.
                        alpha = 0.15  # EMA smoothing factor (lower = slower adaptation)

                        if self.vjepa_last_vector is not None:
                            # Predicted next state = EMA of recent vectors
                            predicted = (
                                self.vjepa_last_vector
                            )  # simplest: predict "same as last"
                            if (
                                hasattr(self, "_vjepa_ema")
                                and self._vjepa_ema is not None
                            ):
                                predicted = self._vjepa_ema  # EMA-smoothed prediction

                            # Prediction error = how much reality differs from prediction
                            cos_pred = np.dot(curr, predicted) / (
                                np.linalg.norm(curr) * np.linalg.norm(predicted) + 1e-8
                            )
                            prediction_error = 1.0 - cos_pred
                            m.record_gauge("vjepa.prediction_error", prediction_error)

                            # Frame-to-frame change (raw, unsmoothed)
                            cos_raw = np.dot(curr, self.vjepa_last_vector) / (
                                np.linalg.norm(curr)
                                * np.linalg.norm(self.vjepa_last_vector)
                                + 1e-8
                            )
                            change_score = 1.0 - cos_raw
                            m.record_gauge("vjepa.change_score", change_score)

                            if change_score > self._vjepa_change_threshold:
                                vjepa_changed = True
                                logger.info(
                                    "[%s] V-JEPA scene change: %.4f (pred_err=%.4f)",
                                    now_str,
                                    change_score,
                                    prediction_error,
                                )

                        # --- Baseline Anomaly (long-term) ---
                        if len(self.vjepa_history) >= 10:
                            hist_vecs = np.array(
                                [h[1] for h in self.vjepa_history[-50:]]
                            )
                            mean_vec = hist_vecs.mean(axis=0)
                            cos_baseline = np.dot(curr, mean_vec) / (
                                np.linalg.norm(curr) * np.linalg.norm(mean_vec) + 1e-8
                            )
                            vjepa_score = 1.0 - cos_baseline
                            m.record_gauge("vjepa.anomaly_score", vjepa_score)
                            m.record_gauge("vjepa.cosine_sim", cos_baseline)

                            if vjepa_score > self._vjepa_anomaly_threshold:
                                vjepa_anomaly = True
                                pred_err = m._gauges.get("vjepa.prediction_error", 0)
                                logger.info(
                                    "[%s] V-JEPA ANOMALY: baseline=%.4f pred_err=%.4f — scene shifted!",
                                    now_str,
                                    vjepa_score,
                                    pred_err,
                                )

                        # Update EMA (smoothed prediction of "what next frame should look like")
                        if not hasattr(self, "_vjepa_ema") or self._vjepa_ema is None:
                            self._vjepa_ema = curr.copy()
                        else:
                            self._vjepa_ema = (
                                alpha * curr + (1 - alpha) * self._vjepa_ema
                            )

                        self.vjepa_last_vector = curr
                        m.record_gauge("vjepa.history_size", len(self.vjepa_history))

                        # Store vector in history
                        self.vjepa_history.append(
                            (datetime.now(timezone.utc).isoformat(), curr.tolist())
                        )
                        if len(self.vjepa_history) > 500:
                            self.vjepa_history = self.vjepa_history[-500:]

                        # Persist to DB immediately (no more waiting for flush)
                        if self.db:
                            try:
                                self.db.save_vjepa_vector(
                                    self.camera_id,
                                    datetime.now(timezone.utc).isoformat(),
                                    curr,
                                    anomaly_score=vjepa_score,
                                    change_score=m._gauges.get("vjepa.change_score", 0),
                                    prediction_error=m._gauges.get(
                                        "vjepa.prediction_error", 0
                                    ),
                                )
                            except Exception:
                                pass
                except Exception as e:
                    logger.warning("V-JEPA error: %s", e)

        # Decision: should we run VLM?
        # YOLO count change with tolerance — ignore small fluctuations in busy scenes
        people_delta = abs(current[0] - self._last_counts[0])
        vehicle_delta = abs(current[1] - self._last_counts[1])
        yolo_changed = (
            people_delta >= self._yolo_change_threshold
            or vehicle_delta >= self._yolo_change_threshold
        )
        any_change = yolo_changed or vjepa_changed or vjepa_anomaly

        if any_change:
            self._unchanged_streak = 0
            # Reset to short interval when scene is active
            self._force_vlm_every = self._force_vlm_min
        else:
            self._unchanged_streak += 1

        force_refresh = self._unchanged_streak >= self._force_vlm_every

        if force_refresh:
            # Adaptive backoff: double the interval (up to max) for stable scenes
            self._force_vlm_every = min(self._force_vlm_every * 2, self._force_vlm_max)

        run_vlm = yolo_changed or vjepa_changed or vjepa_anomaly or force_refresh

        if not run_vlm:
            m.increment("vlm_skipped")
            # Still persist V-JEPA vectors periodically
            if self.stats["frames"] % 50 == 0 and self.vjepa_history:
                self._save_vjepa_history()
            return

        prev_counts = self._last_counts  # save before overwrite for change hints
        self._last_counts = current
        crops = yolo.get("crops_b64", yolo.get("crops", []))
        trigger_reason = []
        if yolo_changed:
            trigger_reason.append("yolo_count_change")
        if vjepa_changed:
            trigger_reason.append(
                f"vjepa_scene_change({m._gauges.get('vjepa.change_score', 0):.3f})"
            )
        if vjepa_anomaly:
            trigger_reason.append(f"vjepa_anomaly({vjepa_score:.3f})")
        if force_refresh:
            trigger_reason.append("periodic_refresh")

        if force_refresh and not yolo_changed and not vjepa_changed:
            logger.info("[%s] Periodic refresh (%dp, %dv)", now_str, people, vehicles)
            self._unchanged_streak = 0

        # Layer 2: Describe (expensive — VLM via trio-core API, ~10-30s)
        # Adaptive VLM prompting — V-JEPA change magnitude determines prompt strategy
        from cortex.context import format_context_for_vlm

        ext_context = format_context_for_vlm(self.camera_id, self.camera_name)
        vlm_context = now_str
        if temporal_context:
            vlm_context += f" | {temporal_context}"
        if ext_context:
            vlm_context += f" | {ext_context}"

        # V-JEPA-driven adaptive prompt: the bigger the change, the more detail we ask for
        change_score = m._gauges.get("vjepa.change_score", 0)
        vlm_prompt_mode = "full"  # default

        if vjepa_anomaly:
            vlm_prompt_mode = "anomaly"
            vlm_context += (
                " | URGENT ANOMALY: Scene has shifted significantly from baseline. "
                "Describe what is UNUSUAL or DIFFERENT. Focus on new objects, "
                "missing objects, changed activity patterns."
            )
        elif vjepa_changed and change_score > 0.03:
            vlm_prompt_mode = "change"
            vlm_context += (
                " | SCENE CHANGED: Describe only what is NEW or DIFFERENT. "
                "Identify new people, vehicles, or activities. Be concise."
            )
        elif vjepa_changed or yolo_changed:
            vlm_prompt_mode = "subtle"
            vlm_context += (
                " | Minor change detected. Briefly note what shifted: "
                "new arrivals, departures, movement. One to two sentences max."
            )
        elif force_refresh:
            vlm_prompt_mode = "refresh"
            vlm_context += (
                " | Periodic check. If scene looks the same as before, "
                "respond with 'No significant change.' only. "
                "Otherwise briefly describe differences."
            )

        # Add scene knowledge for familiar locations
        familiarity = getattr(self, "_vjepa_familiarity", 0.0)
        baseline = self.memory.get_baseline(self.camera_id, self.camera_name)
        if familiarity > 0.99 and baseline.learned_scene_type:
            vlm_context += f" | KNOWN SCENE: {baseline.learned_scene_type}."
            if baseline.typical_actions:
                vlm_context += f" Typical: {', '.join(baseline.typical_actions[:3])}."
            if yolo_changed:
                prev_p, prev_v = prev_counts or (0, 0)
                vlm_context += (
                    f" Counts: people {prev_p}→{people}, vehicles {prev_v}→{vehicles}."
                )

        logger.debug(
            "[%s] VLM prompt mode: %s (change=%.4f, anomaly=%.4f)",
            now_str,
            vlm_prompt_mode,
            change_score,
            vjepa_score,
        )

        # Run in thread to avoid blocking the event loop (self-HTTP deadlock)
        with m.measure("vlm"):
            desc, entities = await asyncio.to_thread(
                self.describe, frame_bgr, crops, vlm_context
            )
        # Reject degenerate VLM output (repeated chars, gibberish)
        if desc and len(set(desc.strip()[:50])) <= 3:
            logger.warning("VLM degenerate output detected, skipping: %s", desc[:30])
            desc = ""
        # Strip any leaked prompt fragments from VLM response (case-insensitive)
        import re as _re

        for pat in [
            r"Focus on what is NEW.*?background\.?",
            r"KNOWN SCENE:.*?\.",
            r"Typical:[^.]*\.?",
            r"Focus on what is\b[^.]*\.?",
            r"what is NEW.*?UNUSUAL[^.]*\.?",
            r"not the background\.?",
            r"CHANGE DETECTED:.*?WHO is new\.",
            r"Describe specifically WHAT changed.*?\.",
            r"<\d+\.\d+ seconds?>",
            r"---\s*Intelligence\s*---.*",
        ]:
            desc = _re.sub(pat, "", desc, flags=_re.IGNORECASE).strip(" .|—-,")
        # Strip leading scene-type echo (e.g. "urban plaza. , A crowd..." → "A crowd...")
        desc = _re.sub(
            r"^(public|residential|urban|suburban|rural|industrial|commercial|parking)\s+\w+\.?\s*[,;—-]?\s*",
            "",
            desc,
            flags=_re.IGNORECASE,
        ).strip()
        # If nothing meaningful remains, discard
        if len(desc) < 30:
            desc = ""
        entities["people_count"] = people
        self.stats["vlm_calls"] += 1
        m.increment("vlm_calls")
        m.record_gauge("vlm.description_length", len(desc))

        # Quality metrics for VLM extraction
        desc_lower = desc.lower()
        action_words = [
            "walking",
            "standing",
            "sitting",
            "running",
            "waiting",
            "crossing",
            "parked",
            "moving",
            "stopped",
            "congregating",
            "strolling",
            "sightseeing",
        ]
        m.record_gauge(
            "vlm.action_count", sum(1 for w in action_words if w in desc_lower)
        )
        m.record_gauge(
            "vlm.has_location",
            1
            if any(
                w in desc_lower
                for w in ["times square", "new york", "dublin", "airport", "parking"]
            )
            else 0,
        )
        m.record_gauge("vlm.has_scene_type", 1 if entities.get("scene_type") else 0)
        m.record_gauge(
            "vlm.has_activity_level", 1 if entities.get("activity_level") else 0
        )
        m.record_gauge(
            "vlm.vehicle_detail",
            sum(
                1
                for v in entities.get("vehicles", [])
                if v.get("make") or v.get("action")
            ),
        )
        m.record_gauge(
            "vlm.person_actions",
            sum(1 for p in entities.get("persons", []) if p.get("action")),
        )

        logger.info(
            "[%s] %d people, %d vehicles (%.1fs) | %s",
            now_str,
            people,
            vehicles,
            time.time() - t0,
            desc[:80],
        )

        # Layer 2.5: Entity Identity
        with m.measure("entity_tracking"):
            tracked_entities = self._track_entities(entities, yolo, desc)
        n_tracked = len(tracked_entities) if tracked_entities else 0
        n_regular = sum(1 for te in (tracked_entities or []) if te.is_regular)
        m.record_gauge("entities.matched", n_tracked)
        m.record_gauge("entities.regular", n_regular)
        m.record_gauge(
            "entities.total_known",
            len(self.entity_tracker.entities) if self.entity_tracker else 0,
        )
        # Periodic entity merge (every 20 VLM calls)
        if self.entity_tracker and self.stats["vlm_calls"] % 20 == 0:
            # Get IDs before merge to know which were removed
            before_ids = set(
                e.entity_id
                for e in self.entity_tracker.entities.values()
                if e.camera_id == self.camera_id
            )
            merged = self.entity_tracker.merge_similar_entities(self.camera_id)
            if merged and self.db:
                after_ids = set(
                    e.entity_id
                    for e in self.entity_tracker.entities.values()
                    if e.camera_id == self.camera_id
                )
                for removed_id in before_ids - after_ids:
                    self.db.delete_entity(removed_id, self.camera_id)
                logger.info(
                    "Entity merge: combined %d similar entities, cleaned DB", merged
                )
        if tracked_entities:
            entity_names = self.entity_tracker.entity_names_for_description(
                tracked_entities
            )
            # Enrich description with tracked entity names
            desc = f"{desc} [Entities: {entity_names}]"
            # Store tracked entity IDs in the entities dict for downstream use
            entities["tracked_entities"] = [
                {
                    "entity_id": te.entity_id,
                    "display_name": te.display_name,
                    "confidence": te.confidence,
                    "times_seen": te.times_seen,
                    "is_regular": te.is_regular,
                }
                for te in tracked_entities
            ]

        # Layer 3: Remember
        with m.measure("memory"):
            self.remember(entities, desc, people, vehicles)

        # Layer 3b: Persist knowledge (activity patterns + entities) to DB
        # Note: scene snapshots now written via store() → save_observation()
        if self.db:
            try:
                now_iso = datetime.now(timezone.utc).isoformat()
                now_dt = datetime.now(timezone.utc)
                # Extract activities from VLM entities
                activities = []
                for p in entities.get("persons", []):
                    a = p.get("action", "")
                    if a and len(a) > 3:
                        a = a.split(",")[0].split(";")[0].strip()[:60]
                        activities.append(a)
                for v in entities.get("vehicles", []):
                    a = v.get("action", "")
                    if a and len(a) > 3:
                        a = a.split(",")[0].split(";")[0].strip()[:60]
                        activities.append(f"vehicle:{a}")
                # Activity patterns (Knowledge layer)
                for act in activities[:5]:
                    self.db.upsert_activity_pattern(
                        self.camera_id, act, now_dt.hour, now_dt.weekday(), now_iso
                    )
                # Tracked entities (Knowledge layer)
                if tracked_entities:
                    for te in tracked_entities:
                        self.db.save_entity(
                            te.entity_id,
                            self.camera_id,
                            te.entity_type,
                            te.appearance_key,
                            te.display_name,
                            te.times_seen,
                            te.is_regular,
                            te.confidence,
                            te.first_seen,
                            te.last_seen,
                            te.spatial_cluster,
                            te.visit_timestamps[-50:],
                        )
            except Exception as e:
                logger.warning("DB persist error: %s", e)

        # Layer 4: Assess
        with m.measure("assess"):
            change, severity = self.assess(entities, desc)
        m.record_gauge(
            "assess.severity",
            {"info": 0, "medium": 1, "high": 2, "critical": 3}.get(severity, 0),
        )

        # Layer 5: Synthesize (baseline + dwell + anomaly scoring)
        with m.measure("synthesis"):
            insights = (
                self.synthesis.process_event(
                    self.camera_id,
                    people,
                    vehicles,
                    entities,
                    desc,
                    datetime.now(timezone.utc).isoformat(),
                )
                or []
            )
        m.record_gauge("synthesis.insight_count", len(insights))
        try:
            now_dt = datetime.now()
            bl_key = (self.camera_id, now_dt.hour, now_dt.weekday(), "people_count")
            bl = self.synthesis.baseline_engine._baselines.get(bl_key)
            m.record_gauge("synthesis.baseline_samples", bl.n_samples if bl else 0)
        except Exception:
            m.record_gauge("synthesis.baseline_samples", 0)
        if insights:
            self.stats["insights_generated"] += len(insights)
            m.increment("insights_generated", len(insights))
            for ins in insights:
                logger.info(
                    "  INSIGHT [%s] %s: %s",
                    ins.severity,
                    ins.insight_type,
                    ins.narrative[:100],
                )

        # Layer 5b: World Model — entity type anomaly detection
        with m.measure("world_model"):
            actual_for_wm = entities.get("tracked_entities", [])
            # Add entity_type from VLM data
            for te in actual_for_wm:
                if "entity_type" not in te:
                    te["entity_type"] = (
                        "vehicle"
                        if "vehicle" in te.get("display_name", "").lower()
                        else "person"
                    )
            # Also add un-tracked entities from YOLO counts
            if people > 0 and not any(
                a.get("entity_type") == "person" for a in actual_for_wm
            ):
                actual_for_wm.append(
                    {"entity_type": "person", "display_name": f"{people} pedestrians"}
                )
            if vehicles > 0 and not any(
                a.get("entity_type") == "vehicle" for a in actual_for_wm
            ):
                actual_for_wm.append(
                    {"entity_type": "vehicle", "display_name": f"{vehicles} vehicles"}
                )

            routines = []
            if self.entity_tracker:
                from cortex.world_model import extract_routines

                routines = extract_routines(
                    list(self.entity_tracker.entities.values()), self.camera_id
                )

            scene_state = self.world_model.predict_and_compare(
                self.camera_id, routines, actual_for_wm, description=desc
            )

            for anomaly in scene_state.anomalies:
                if anomaly.severity in ("high", "critical"):
                    logger.info(
                        "  WORLD MODEL [%s] %s: %s",
                        anomaly.severity.upper(),
                        anomaly.anomaly_type,
                        anomaly.explanation,
                    )
                    # Convert to insight for storage
                    from cortex.synthesis import Insight

                    insights.append(
                        Insight(
                            camera_id=self.camera_id,
                            insight_type=f"world_model_{anomaly.anomaly_type}",
                            severity=anomaly.severity,
                            confidence=anomaly.confidence,
                            narrative=anomaly.explanation,
                            timestamp=datetime.now(timezone.utc).isoformat(),
                        )
                    )
            m.record_gauge("world_model.anomalies", len(scene_state.anomalies))

            # Persist scene profiles periodically
            if self.stats["events_stored"] % 10 == 0:
                self.world_model.save_profiles(
                    str(Path(__file__).parent / "memory_store" / "scene_profiles.json")
                )

        # V-JEPA 2 anomaly → insight with semantic retrieval + weather context
        if vjepa_anomaly:
            from cortex.synthesis import Insight

            pred_err = (
                m._gauges.get("vjepa.prediction_error", 0)
                if hasattr(m, "_gauges")
                else 0
            )
            narrative = (
                f"Scene shifted from learned baseline (anomaly={vjepa_score:.3f})."
            )
            if pred_err > 0.03:
                narrative += " Visual dynamics deviate from predicted trajectory."

            # Semantic retrieval: find similar past moments via DB
            if self.vjepa_last_vector is not None and self.db:
                similar = self.db.find_similar_vectors(
                    self.camera_id, self.vjepa_last_vector, top_k=1
                )
                if similar:
                    ts = similar[0]["timestamp"][:16].replace("T", " ")
                    narrative += f" Most similar past moment: {ts} (similarity={similar[0]['similarity']})."

            # Weather context for attribution
            from cortex.context import format_context_for_insight

            weather_ctx = format_context_for_insight(self.camera_id)
            if weather_ctx:
                narrative += f" Context: {weather_ctx}."

            insights.append(
                Insight(
                    camera_id=self.camera_id,
                    insight_type="vjepa_scene_shift",
                    severity="high" if vjepa_score > 0.1 else "medium",
                    confidence=min(1.0, vjepa_score * 10),
                    narrative=narrative,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                )
            )

        # Update world model's V-JEPA history for semantic retrieval
        if self.vjepa_last_vector is not None:
            self.world_model.update_vjepa_history(
                self.camera_id,
                datetime.now(timezone.utc).isoformat(),
                self.vjepa_last_vector.tolist(),
            )

        # Add trigger reason + context to metadata
        entities["_trigger"] = "+".join(trigger_reason) if trigger_reason else "unknown"
        entities["_vjepa_score"] = round(vjepa_score, 4) if vjepa_score else 0
        from cortex.context import get_context

        ctx = get_context(self.camera_id)
        if ctx.weather:
            entities["_weather"] = ctx.weather
        if ctx.local_time:
            entities["_local_time"] = ctx.local_time

        # Persist V-JEPA history periodically
        if self.stats["events_stored"] % 10 == 0:
            self._save_vjepa_history()

        # Enrich ALL insights with weather context if relevant
        from cortex.context import format_context_for_insight

        weather_note = format_context_for_insight(self.camera_id)

        # Elevate severity if World Model or Synthesis found something significant
        if insights:
            max_insight_severity = max(
                (
                    {"info": 0, "medium": 1, "high": 2, "critical": 3}.get(
                        i.severity, 0
                    )
                    for i in insights
                ),
                default=0,
            )
            current_severity = {"info": 0, "medium": 1, "high": 2, "critical": 3}.get(
                severity, 0
            )
            if max_insight_severity > current_severity:
                severity = {0: "info", 1: "medium", 2: "high", 3: "critical"}[
                    max_insight_severity
                ]

            # Append insight narratives + weather context to description
            insight_lines = []
            for i in insights:
                line = f"[{i.severity.upper()}] {i.narrative}"
                # Add weather to count-based insights (helps attribution)
                if (
                    weather_note
                    and "count" in i.insight_type.lower()
                    and weather_note not in i.narrative
                ):
                    line += f" (Note: {weather_note})"
                insight_lines.append(line)
            # Insights stored in entities metadata (not in description — avoids leaking internal markers)
            # desc stays clean for user-facing display

            # Add insights to entities metadata for structured access
            entities["insights"] = [
                {
                    "type": i.insight_type,
                    "severity": i.severity,
                    "narrative": i.narrative,
                    "confidence": getattr(i, "confidence", 0),
                }
                for i in insights
            ]

        # Pass YOLO detection metadata for LPR/face recognition in store()
        yolo_dets_raw = [
            {
                "bbox": c.get("bbox", c.get("xyxy", [])),
                "class": c.get("class", c.get("label", "")),
            }
            for c in crops
            if isinstance(c, dict) and (c.get("bbox") or c.get("xyxy"))
        ]
        entities["_yolo_detections"] = yolo_dets_raw
        if yolo_dets_raw:
            logger.info(
                "  YOLO dets for LPR/face: %d (classes: %s)",
                len(yolo_dets_raw),
                [d["class"] for d in yolo_dets_raw[:5]],
            )

        # Layer 6: Store (pass frame_bgr for LPR/face — avoids reading low-res JPEG back from disk)
        with m.measure("store"):
            await self.store(
                desc,
                jpeg,
                entities,
                people,
                vehicles,
                change,
                severity,
                frame_bgr=frame_bgr,
            )
        m.increment("events_stored")

        # Record end-to-end latency
        m.record_gauge("pipeline.e2e_ms", (time.time() - t0) * 1000)

        # Periodic metrics save (every 5 events, shared via file for API server)
        if self.stats["events_stored"] % 5 == 0:
            from cortex.metrics import save_metrics

            save_metrics(
                str(Path(__file__).parent / "memory_store" / "pipeline_metrics.json")
            )

    def _save_vjepa_history(self):
        """V-JEPA vectors are now saved to DB immediately. This is a no-op."""
        pass

    def _track_entities(self, entities: dict, yolo: dict, desc: str) -> list:
        """Extract detections from VLM entities + YOLO crops and match to tracked entities.

        Builds detection dicts from:
          - entities["vehicles"] — VLM-extracted vehicle descriptions with optional bbox
          - entities["persons"]  — VLM-extracted person descriptions with optional bbox
          - yolo["crops_b64"]    — YOLO crop metadata (has bbox coordinates)
        """

        if not self.entity_tracker:
            return []

        detections = []

        # Extract vehicles from VLM entities
        for v in entities.get("vehicles", []):
            # Support both old format (color/brand/type) and new format (color/make/type/action)
            color = v.get("color", "")
            make = v.get("make", v.get("brand", ""))
            vtype = v.get("type", "")
            action = v.get("action", "")
            raw = f"{color} {make} {vtype}".strip()
            if action and action not in ("unknown", ""):
                raw = f"{raw} ({action})"
            if not raw or len(raw) < 3:
                continue

            centroid = v.get("centroid", (0.0, 0.0))
            bbox = v.get("bbox")
            if bbox and not any(centroid):
                centroid = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)

            detections.append(
                {
                    "description": raw,
                    "centroid": centroid,
                    "type": "vehicle",
                }
            )

        # Extract persons from VLM entities
        for p in entities.get("persons", []):
            # Support both old format (attire/role) and new format (appearance/action/location)
            appearance = p.get("appearance", p.get("attire", ""))
            action = p.get("action", p.get("role", ""))
            location = p.get("location", "")
            raw = appearance.strip()
            if action and action not in ("unknown", ""):
                raw = f"{raw}, {action}" if raw else action
            if not raw or len(raw) < 3:
                continue

            centroid = p.get("centroid", (0.0, 0.0))
            bbox = p.get("bbox")
            if bbox and not any(centroid):
                centroid = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)

            detections.append(
                {
                    "description": raw,
                    "centroid": centroid,
                    "type": "person",
                }
            )

        if not detections:
            return []

        tracked = self.entity_tracker.process_detections(detections, self.camera_id)

        # Periodic save (every 5 events)
        if self.stats["events_stored"] % 5 == 0:
            self.entity_tracker.save()

        return tracked

    def finish(self):
        """Final save and cleanup on shutdown."""
        self.memory.save()
        self.synthesis.save()
        if self.entity_tracker:
            self.entity_tracker.save()
        if self.db:
            self.db.close()
        logger.info(
            "Final save: %d episodes, %d obs, %d insights generated",
            len(self.memory.episodic),
            self.memory.get_baseline(
                self.camera_id, self.camera_name
            ).total_observations,
            self.stats["insights_generated"],
        )


# Legacy removed: _vjepa_periodic_check, run_rtsp, run_earthcam (2026-04-01)
# All sources now use run_provider() + new StreamProvider architecture


async def run_provider(
    pipeline: UnifiedPipeline, provider, buffer, hours: float, source_name: str = ""
):
    """Generic source adapter for new-style StreamProviders.

    Works with RTSPProvider, FfmpegHttpIngest, YouTubeProvider — any provider
    that pushes frames into a MediaBuffer.
    """
    end_time = time.time() + hours * 3600
    logger.info("Provider source started: %s (%.1f hours)", source_name, hours)

    await provider.start()
    frame_count = 0

    try:
        while time.time() < end_time:
            result = await buffer.get_frame(timeout_seconds=60)
            if result is None:
                if not provider.is_connected():
                    logger.warning("Provider disconnected, waiting for reconnect...")
                    await asyncio.sleep(5)
                continue

            frame_bgr, timestamp = result
            _, jpeg_buf = cv2.imencode(
                ".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85]
            )
            jpeg = jpeg_buf.tobytes()
            frame_count += 1

            await pipeline.process_frame(frame_bgr, jpeg)

            if frame_count % 100 == 0:
                logger.info(
                    "Provider %s: %d frames processed", source_name, frame_count
                )
    except asyncio.CancelledError:
        logger.info("Provider %s cancelled after %d frames", source_name, frame_count)
    finally:
        await provider.stop()
        await buffer.release()
        pipeline.finish()
        logger.info("Provider %s finished: %d frames total", source_name, frame_count)


def _make_buffer_and_settings():
    """Create MediaBuffer + StreamSettings for new-style providers."""
    from cortex.stream.config import StreamSettings
    from cortex.stream.media.source import MediaBuffer

    settings = StreamSettings()
    buffer = MediaBuffer(max_seconds=15.0, max_bytes=8_000_000)
    return buffer, settings


async def run_youtube(pipeline: UnifiedPipeline, youtube_url: str, hours: float):
    """YouTube Live source via new provider architecture."""
    from cortex.stream.providers.youtube import YouTubeProvider

    buffer, settings = _make_buffer_and_settings()
    provider = YouTubeProvider(youtube_url, buffer, settings)
    await run_provider(
        pipeline, provider, buffer, hours, source_name=f"youtube:{youtube_url[:50]}"
    )


async def run_rtsp_v2(pipeline: UnifiedPipeline, rtsp_url: str, hours: float):
    """RTSP source via new provider architecture."""
    from cortex.stream.providers.rtsp import RTSPProvider

    buffer, settings = _make_buffer_and_settings()
    provider = RTSPProvider(rtsp_url, buffer, settings)
    await run_provider(
        pipeline, provider, buffer, hours, source_name=f"rtsp-v2:{rtsp_url[:50]}"
    )


async def run_hls(pipeline: UnifiedPipeline, hls_url: str, hours: float):
    """HLS/HTTP source via new provider architecture."""
    from cortex.stream.providers.ffmpeg_http import FfmpegHttpIngest

    buffer, _settings = _make_buffer_and_settings()
    provider = FfmpegHttpIngest(hls_url, buffer)
    await run_provider(
        pipeline, provider, buffer, hours, source_name=f"hls:{hls_url[:50]}"
    )


async def run_earthcam_v2(pipeline: UnifiedPipeline, cam_key: str, hours: float):
    """EarthCam via new provider architecture with automatic HLS token refresh.

    EarthCam HLS tokens expire every ~25 minutes. This function starts the
    FfmpegHttpIngest provider and runs a background task that refreshes the
    URL before the token expires.
    """
    from cortex.stream.providers.ffmpeg_http import FfmpegHttpIngest
    from earthcam_proxy import fetch_stream_url

    initial_url = fetch_stream_url(cam_key)
    if not initial_url:
        logger.error("Cannot get initial stream URL for EarthCam %s", cam_key)
        return

    buffer, _settings = _make_buffer_and_settings()
    earthcam_headers = (
        "User-Agent: Mozilla/5.0\r\nReferer: https://www.earthcam.com/\r\n"
    )
    provider = FfmpegHttpIngest(initial_url, buffer, headers=earthcam_headers)

    # Background token refresh — every 20 minutes (tokens expire at ~25-30min)
    REFRESH_INTERVAL = 20 * 60  # 20 minutes

    async def _token_refresher():
        while True:
            await asyncio.sleep(REFRESH_INTERVAL)
            try:
                new_url = fetch_stream_url(cam_key)
                if new_url:
                    provider.refresh_url(new_url)
                    logger.info("EarthCam %s: HLS token refreshed", cam_key)
                else:
                    logger.warning(
                        "EarthCam %s: token refresh failed (no URL)", cam_key
                    )
            except Exception as e:
                logger.warning("EarthCam %s: token refresh error: %s", cam_key, e)

    refresh_task = asyncio.create_task(_token_refresher())
    try:
        await run_provider(
            pipeline, provider, buffer, hours, source_name=f"earthcam:{cam_key}"
        )
    finally:
        refresh_task.cancel()
        try:
            await refresh_task
        except asyncio.CancelledError:
            pass


async def run_file(
    pipeline: UnifiedPipeline, file_path: str, hours: float, interval: int
):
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
    parser.add_argument(
        "--source",
        required=True,
        choices=["rtsp", "earthcam", "file", "youtube", "hls"],
    )
    parser.add_argument("--camera-id", required=True)
    parser.add_argument("--camera-name", default="")
    parser.add_argument("--hours", type=float, default=4)
    parser.add_argument(
        "--interval",
        type=int,
        default=120,
        help="Seconds between captures (earthcam/file)",
    )

    # Source-specific
    parser.add_argument("--rtsp-url", help="RTSP URL")
    parser.add_argument("--earthcam-id", help="EarthCam camera key")
    parser.add_argument("--file", help="Video file path")
    parser.add_argument("--youtube-url", help="YouTube video/live URL")
    parser.add_argument("--hls-url", help="HLS/HTTP stream URL")

    args = parser.parse_args()

    camera_name = args.camera_name or args.camera_id
    pipeline = UnifiedPipeline(args.camera_id, camera_name)
    pipeline.init_components()

    # Register camera if not exists (PG)
    if os.environ.get("DATABASE_URL", ""):
        try:
            from cortex.pg import db_conn

            with db_conn() as conn:
                row = conn.execute(
                    "SELECT id FROM cameras WHERE id = ?", (args.camera_id,)
                ).fetchone()
                if not row:
                    now = datetime.now(timezone.utc).isoformat()
                    source = (
                        args.rtsp_url
                        or (
                            f"earthcam://{args.earthcam_id}"
                            if args.earthcam_id
                            else None
                        )
                        or args.file
                        or "unknown"
                    )
                    conn.execute(
                        "INSERT INTO cameras (id, name, source_url, enabled, created_at) VALUES (?, ?, ?, 1, ?)",
                        (args.camera_id, camera_name, source, now),
                    )
                    logger.info("Registered camera in PG: %s", args.camera_id)
        except Exception as e:
            logger.warning("Failed to register camera in PG: %s", e)

    logger.info("=" * 60)
    logger.info("  TRIO UNIFIED PIPELINE")
    logger.info("  Camera: %s (%s)", camera_name, args.camera_id)
    logger.info("  Source: %s", args.source)
    logger.info("  Duration: %.1f hours", args.hours)
    logger.info(
        "  Architecture: Stream → MOG2 → YOLO → (changed?) → VLM → Memory → Store"
    )
    logger.info("=" * 60)

    if args.source == "rtsp":
        if not args.rtsp_url:
            parser.error("--rtsp-url required for RTSP source")
        await run_rtsp_v2(pipeline, args.rtsp_url, args.hours)
    elif args.source == "earthcam":
        if not args.earthcam_id:
            parser.error("--earthcam-id required for EarthCam source")
        await run_earthcam_v2(pipeline, args.earthcam_id, args.hours)
    elif args.source == "youtube":
        url = args.youtube_url
        if not url:
            parser.error("--youtube-url required for YouTube source")
        await run_youtube(pipeline, url, args.hours)
    elif args.source == "hls":
        url = args.hls_url
        if not url:
            parser.error("--hls-url required for HLS source")
        await run_hls(pipeline, url, args.hours)
    elif args.source == "file":
        if not args.file:
            parser.error("--file required for file source")
        await run_file(pipeline, args.file, args.hours, args.interval)


if __name__ == "__main__":
    asyncio.run(main())
