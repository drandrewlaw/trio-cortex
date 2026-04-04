"""VLM Client — routes to the best available inference backend.

Priority: TRIO_INFERENCE_URL (HTTP) → local GPU (in-process) → VLM_API_BASE (OpenAI-compatible).

Config via env vars:
  TRIO_INFERENCE_URL=http://host:11565  (trio-core HTTP, highest priority)
  VLM_API_BASE=http://localhost:8899/v1  (OpenAI-compatible fallback)
  VLM_API_KEY=sk-xxx                           (API key for OpenAI-compatible)
  VLM_MODEL=gemini-2.5-flash                   (model ID for OpenAI-compatible)
"""

from __future__ import annotations

import base64
import logging
import os
import re
import time

import httpx

logger = logging.getLogger("trio.vlm")

# Config
TRIO_INFERENCE_URL = os.environ.get("TRIO_INFERENCE_URL", "")
VLM_API_BASE = os.environ.get("VLM_API_BASE", "")
VLM_API_KEY = os.environ.get("VLM_API_KEY", "not-needed")
VLM_MODEL = os.environ.get("VLM_MODEL", "mlx-community/Qwen3-VL-8B-Instruct-4bit")


# Fallback so the OpenAI path still has a usable base URL.
if not VLM_API_BASE:
    VLM_API_BASE = "http://localhost:8899/v1"


def _use_trio_core() -> bool:
    """Return True if we should use trio-core's native inference API."""
    return bool(TRIO_INFERENCE_URL)


def _has_hardware_gpu() -> bool:
    try:
        import torch

        if torch.cuda.is_available():
            return True
    except ImportError:
        pass
    try:
        import mlx.core as mlx

        if mlx.metal.is_available():
            return True
    except ImportError:
        pass
    return False


def _strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks from Qwen3 output."""
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


def describe_frame(
    image_b64: str, prompt: str, max_tokens: int = 512, temperature: float = 0.1
) -> dict:
    if _use_trio_core():
        return _describe_trio_core(image_b64, prompt)
    if _has_hardware_gpu():
        return _describe_in_process(image_b64, prompt)
    return _describe_openai(image_b64, prompt, max_tokens, temperature)


def _describe_trio_core(image_b64: str, prompt: str) -> dict:
    """Call trio-core's /api/inference/describe endpoint."""
    t0 = time.time()
    try:
        resp = httpx.post(
            f"{TRIO_INFERENCE_URL}/api/inference/describe",
            json={"image_b64": image_b64, "prompt": prompt},
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()

        text = data.get("text", data.get("description", ""))
        text = _strip_thinking(text)
        latency = (time.time() - t0) * 1000
        logger.info("VLM describe (trio-core): %d chars, %.0fms", len(text), latency)

        return {
            "text": text,
            "latency_ms": latency,
            "model": data.get("model", "trio-core"),
            "usage": data.get("usage", {}),
        }
    except Exception as e:
        latency = (time.time() - t0) * 1000
        logger.error("VLM describe failed (trio-core, %.0fms): %s", latency, e)
        return {
            "text": "ERROR: VLM inference failed",
            "latency_ms": latency,
            "model": "trio-core",
            "error": type(e).__name__,
        }


def _describe_in_process(image_b64: str, prompt: str) -> dict:
    if not _has_hardware_gpu():
        return {
            "text": "ERROR: trio_core not available for in-process inference",
            "latency_ms": 0,
            "model": "in-process",
            "error": "ImportError",
        }
    try:
        from trio_core.engine import TrioCore
        from trio_core.config import EngineConfig

        import numpy as np

        if not os.environ.get("TRIO_MODEL") and os.environ.get("VLM_MODEL"):
            os.environ["TRIO_MODEL"] = os.environ["VLM_MODEL"]

        config = EngineConfig()
        engine = TrioCore(config)
        engine.load()

        t0 = time.time()
        frame_bgr = np.frombuffer(base64.b64decode(image_b64), dtype=np.uint8)
        import cv2

        frame_bgr = cv2.imdecode(frame_bgr, cv2.IMREAD_COLOR)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        import torch

        frame_chw = torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 255.0

        result = engine.analyze_frame(frame_chw, prompt)
        text = _strip_thinking(result.text or "")
        latency = (time.time() - t0) * 1000

        return {
            "text": text,
            "latency_ms": latency,
            "model": config.model,
            "usage": {},
        }
    except Exception as e:
        return {
            "text": f"ERROR: {e}",
            "latency_ms": 0,
            "model": "in-process",
            "error": type(e).__name__,
        }


def _describe_openai(
    image_b64: str, prompt: str, max_tokens: int = 512, temperature: float = 0.1
) -> dict:
    t0 = time.time()
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                },
                {"type": "text", "text": prompt},
            ],
        }
    ]
    try:
        resp = httpx.post(
            f"{VLM_API_BASE}/chat/completions",
            headers={
                "Authorization": f"Bearer {VLM_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": VLM_MODEL,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        text = _strip_thinking(text)
        latency = (time.time() - t0) * 1000
        logger.info(
            "VLM describe (openai): %d chars, %.0fms, model=%s",
            len(text),
            latency,
            VLM_MODEL,
        )
        return {
            "text": text,
            "latency_ms": latency,
            "model": VLM_MODEL,
            "usage": data.get("usage", {}),
        }
    except Exception as e:
        latency = (time.time() - t0) * 1000
        logger.error("VLM describe failed (openai, %.0fms): %s", latency, e)
        return {
            "text": "ERROR: VLM inference failed",
            "latency_ms": latency,
            "model": VLM_MODEL,
            "error": type(e).__name__,
        }


def _detect_in_process(image_b64: str) -> dict:
    if not _has_hardware_gpu():
        return {
            "people_count": 0,
            "vehicle_count": 0,
            "by_class": {},
            "crops_b64": [],
            "error": "trio_core not available",
        }
    try:
        from trio_core.counter import PeopleCounter

        import numpy as np
        import cv2

        frame_bgr = np.frombuffer(base64.b64decode(image_b64), dtype=np.uint8)
        frame_bgr = cv2.imdecode(frame_bgr, cv2.IMREAD_COLOR)

        counter = PeopleCounter()
        result = counter.detect(frame_bgr)

        return result
    except Exception as e:
        logger.error("YOLO detect (in-process) failed: %s", e)
        return {
            "people_count": 0,
            "vehicle_count": 0,
            "by_class": {},
            "crops_b64": [],
            "error": type(e).__name__,
        }


def detect_objects(image_b64: str) -> dict:
    if _use_trio_core():
        try:
            resp = httpx.post(
                f"{TRIO_INFERENCE_URL}/api/inference/detect",
                json={"image_b64": image_b64},
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.error("YOLO detect (HTTP) failed: %s", e)
            return {
                "people_count": 0,
                "vehicle_count": 0,
                "by_class": {},
                "crops_b64": [],
                "error": type(e).__name__,
            }
    if _has_hardware_gpu():
        return _detect_in_process(image_b64)
    return {"people_count": 0, "vehicle_count": 0, "by_class": {}, "crops_b64": []}
