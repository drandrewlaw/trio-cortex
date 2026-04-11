"""VLM scene description + entity extraction — Qwen3-VL-4B via MLX.

Combined L1 + L2 in a single VLM call:
- L1: Describe what's in the frame (natural language)
- L2: Extract structured entities (JSON)

Includes working memory: VLM sees context from previous frames
to understand what CHANGED, not just what IS.

Crop-then-describe: YOLO crops individual objects → VLM describes each
at close range for fine-grained recognition (car brand, dog breed, clothing).
"""

from __future__ import annotations

import json
import logging
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger("cortex.describer")

# Working memory: keep last N observations for context
MAX_WORKING_MEMORY = 5


@dataclass
class Observation:
    """A single observation from working memory."""

    timestamp: str
    description: str
    people_count: int
    vehicle_count: int


class VLMDescriber:
    """VLM-based scene description with working memory context."""

    def __init__(self, model: str = "dealignai/Qwen3.5-VL-4B-4bit-MLX-CRACK"):
        self.model = model
        self.engine = None
        # Working memory: recent observations
        self.working_memory: deque[Observation] = deque(maxlen=MAX_WORKING_MEMORY)

    def load(self):
        sys.path.insert(
            0, str(Path(__file__).parent.parent.parent / "trio-core" / "src")
        )
        from trio_core.engine import TrioCore
        from trio_core.config import EngineConfig

        config = EngineConfig(model=self.model)
        self.engine = TrioCore(config)
        self.engine.load()
        logger.info("VLM loaded: %s", self.model)

    def _build_prompt(self, crop_descriptions: list[str] | None = None) -> str:
        """Build VLM prompt with working memory context."""
        prompt = "You are a security camera AI analyzing a live frame.\n"

        # Inject working memory context
        if self.working_memory:
            prompt += "\nPrevious observations (most recent first):\n"
            for obs in reversed(self.working_memory):
                prompt += f"- {obs.timestamp}: {obs.description} (people={obs.people_count}, vehicles={obs.vehicle_count})\n"
            prompt += "\nBased on the PREVIOUS context, describe what is DIFFERENT in this new frame.\n"
        else:
            prompt += "\nThis is the first observation. Describe everything you see.\n"

        # Inject crop-level details if available
        if crop_descriptions:
            prompt += "\nDetailed object identification from close-up analysis:\n"
            for cd in crop_descriptions:
                prompt += f"- {cd}\n"
            prompt += "\nIncorporate these details into your description.\n"

        prompt += (
            "\nProvide SPECIFIC details: vehicle make/model/color (e.g. 'white Toyota Camry', 'black BMW X5'), "
            "person appearance (age estimate, gender, ethnicity, clothing colors and style, items carried), "
            "animal breed if visible (e.g. 'golden retriever', 'tabby cat').\n"
            "\nFormat your response EXACTLY like:\n"
            "DESCRIPTION: [one detailed sentence with specific identification of all people, vehicles, animals]\n"
            'JSON: {"persons":[{"attire":"description of clothing with colors",'
            '"gender":"male|female|unknown","age_group":"child|teen|young_adult|middle_aged|elderly|unknown",'
            '"ethnicity":"if visible","items":[],"build":"slim|average|heavy|unknown"}],'
            '"vehicles":[{"type":"sedan|suv|truck|van|motorcycle|bicycle|pickup","color":"specific color",'
            '"make":"Toyota|Honda|BMW|Mercedes|Ford|unknown","model":"if identifiable"}],'
            '"animals":[{"type":"dog|cat|bird|other","breed":"specific breed if visible","size":"small|medium|large"}],'
            '"action":"parked|arriving|leaving|walking|running|standing|delivering|cycling|unknown",'
            '"security_relevant":false,"people_count":0,"weather":"sunny|cloudy|rainy|night|dawn|dusk"}'
        )
        return prompt

    def _describe_crop(self, crop_bgr: np.ndarray, obj_class: str) -> str:
        """Describe a single cropped object at close range."""
        # Convert crop to CHW float32
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        crop_chw = crop_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0

        if obj_class in ("car", "truck", "bus", "motorcycle"):
            prompt = (
                "Identify this vehicle in one short phrase. Include: "
                "color, make (Toyota/Honda/BMW/Mercedes/Ford/Volvo/Audi/Tesla/etc), "
                "model if visible, type (sedan/SUV/truck/van/pickup/hatchback). "
                "Example: 'silver Toyota Camry sedan' or 'black BMW X5 SUV'. "
                "Answer with ONLY the identification phrase, nothing else."
            )
        elif obj_class == "person":
            prompt = (
                "Describe this person in one short phrase. Include: "
                "estimated age (child/teen/20s/30s/40s/50s/60s+), gender, "
                "clothing (colors, style), items carried, build. "
                "Example: 'male in his 30s, blue polo shirt, khaki shorts, carrying laptop bag'. "
                "Answer with ONLY the description phrase, nothing else."
            )
        elif obj_class in ("dog", "cat"):
            prompt = (
                f"Identify this {obj_class} in one short phrase. Include breed and size. "
                f"Example: 'medium golden retriever' or 'small black French bulldog'. "
                "Answer with ONLY the identification phrase, nothing else."
            )
        else:
            prompt = f"Identify this {obj_class} in one short phrase."

        try:
            result = self.engine.analyze_frame(crop_chw, prompt)
            text = (result.text or "").strip()
            # Clean up: remove any thinking tags or extra text
            if "<" in text:
                text = text.split(">")[-1].strip()
            return f"{obj_class}: {text}" if text else f"{obj_class}: unidentified"
        except Exception as e:
            logger.debug("Crop describe failed: %s", e)
            return f"{obj_class}: unidentified"

    def describe(
        self,
        frame_chw: np.ndarray,
        timestamp: str = "",
        crops: list[dict] | None = None,
        max_crops: int = 5,
    ) -> tuple[str, dict | None]:
        """Describe a frame using VLM with working memory context.

        Args:
            frame_chw: Full frame in CHW float32 format
            timestamp: Current time string
            crops: Optional list of YOLO crops: [{"class": str, "crop": np.ndarray, ...}]
            max_crops: Maximum number of crops to describe (fewer = faster)

        Returns: (description, entities_dict)
        """
        # Phase 1: Describe individual crops for fine-grained recognition
        crop_descriptions = []
        if crops:
            sorted_crops = sorted(
                crops, key=lambda c: c.get("confidence", 0), reverse=True
            )[:max_crops]
            for crop_info in sorted_crops:
                crop_bgr = crop_info["crop"]
                obj_class = crop_info["class"]
                # Skip tiny crops (< 30px in any dimension — too small for useful description)
                if crop_bgr.shape[0] < 30 or crop_bgr.shape[1] < 30:
                    continue
                desc = self._describe_crop(crop_bgr, obj_class)
                crop_descriptions.append(desc)
                logger.info("  CROP: %s", desc)

        # Phase 2: Full scene description with crop context
        prompt = self._build_prompt(crop_descriptions if crop_descriptions else None)
        result = self.engine.analyze_frame(frame_chw, prompt)
        text = result.text or ""

        # Parse response
        desc = ""
        entities = None

        if "DESCRIPTION:" in text:
            parts = text.split("DESCRIPTION:", 1)[1]
            desc = (
                parts.split("JSON:", 1)[0].strip()
                if "JSON:" in parts
                else parts.strip()
            )
        else:
            desc = (
                text.split("JSON:", 1)[0].strip() if "JSON:" in text else text.strip()
            )

        if "JSON:" in text:
            jtext = text.split("JSON:", 1)[1].strip()
            s, e = jtext.find("{"), jtext.rfind("}")
            if s >= 0 and e > s:
                try:
                    entities = json.loads(jtext[s : e + 1])
                except json.JSONDecodeError:
                    pass

        # Update working memory
        people = 0
        vehicles = 0
        if entities:
            people = entities.get("people_count", len(entities.get("persons", [])))
            vehicles = len(entities.get("vehicles", []))

        self.working_memory.append(
            Observation(
                timestamp=timestamp,
                description=desc[:200],
                people_count=people,
                vehicle_count=vehicles,
            )
        )

        return desc, entities
