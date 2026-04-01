"""VLM Client — OpenAI-compatible API for vision inference.

Replaces the direct trio-core engine dependency. Works with:
  - rapid-mlx (local dev, OpenAI-compatible)
  - Alibaba Cloud DashScope (Qwen3-VL)
  - Any OpenAI-compatible vision API

Config via env vars:
  VLM_API_BASE=http://localhost:8899/v1     (rapid-mlx / local)
  VLM_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1  (Ali Cloud)
  VLM_API_KEY=sk-xxx                        (API key)
  VLM_MODEL=mlx-community/Qwen3-VL-8B-Instruct-4bit  (model ID)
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
VLM_API_BASE = os.environ.get("VLM_API_BASE", "http://localhost:8899/v1")
VLM_API_KEY = os.environ.get("VLM_API_KEY", "not-needed")
VLM_MODEL = os.environ.get("VLM_MODEL", "mlx-community/Qwen3-VL-8B-Instruct-4bit")


def _strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks from Qwen3 output."""
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


def describe_frame(image_b64: str, prompt: str, max_tokens: int = 512,
                   temperature: float = 0.1) -> dict:
    """Send image to VLM API and get description.

    Args:
        image_b64: Base64-encoded JPEG image
        prompt: Text prompt for the VLM
        max_tokens: Max generation tokens
        temperature: Sampling temperature

    Returns:
        {"text": "...", "latency_ms": N, "model": "..."}
    """
    t0 = time.time()

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{image_b64}"
                    }
                },
                {
                    "type": "text",
                    "text": prompt
                }
            ]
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
        logger.info("VLM describe: %d chars, %.0fms, model=%s", len(text), latency, VLM_MODEL)

        return {
            "text": text,
            "latency_ms": latency,
            "model": VLM_MODEL,
            "usage": data.get("usage", {}),
        }

    except Exception as e:
        latency = (time.time() - t0) * 1000
        logger.error("VLM describe failed (%.0fms): %s", latency, e)
        return {
            "text": "ERROR: VLM inference failed",
            "latency_ms": latency,
            "model": VLM_MODEL,
            "error": type(e).__name__,
        }


def detect_objects(image_b64: str) -> dict:
    """YOLO detection via trio-core inference API (still needed for counting).

    This calls the YOLO endpoint which remains in trio-core/edge.
    In cloud mode, this could also be a separate YOLO microservice.
    """
    inference_url = os.environ.get("INFERENCE_URL", "http://localhost:8000")
    try:
        resp = httpx.post(
            f"{inference_url}/api/inference/detect",
            json={"image_b64": image_b64},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.error("YOLO detect failed: %s", e)
        return {"people_count": 0, "vehicle_count": 0, "by_class": {}, "crops_b64": []}
