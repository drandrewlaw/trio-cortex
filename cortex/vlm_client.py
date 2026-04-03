"""VLM Client — supports trio-core inference API and OpenAI-compatible APIs.

Auto-detects which protocol to use based on VLM_API_BASE:
  - If VLM_API_BASE contains '/api/inference' or TRIO_INFERENCE_URL is set,
    uses trio-core's native /api/inference/describe endpoint.
  - Otherwise uses OpenAI-compatible /v1/chat/completions.

Config via env vars:
  TRIO_INFERENCE_URL=http://70.69.192.6:11565  (trio-core — preferred)
  VLM_API_BASE=http://localhost:8899/v1        (OpenAI-compatible fallback)
  VLM_API_KEY=sk-xxx                           (API key for OpenAI-compatible)
  VLM_MODEL=gemini-2.5-flash                   (model ID for OpenAI-compatible)
"""

from __future__ import annotations

import base64
import importlib.util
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


def _has_local_trio_core() -> bool:
    """Return True when local trio_core inference is importable in this environment."""
    return importlib.util.find_spec("trio_core") is not None


# When neither TRIO_INFERENCE_URL nor VLM_API_BASE is explicitly set, derive
# the inference URL from the cortex server's own host/port.  This handles the
# common case where the pipeline runs inside the cortex server process and
# should call back into itself for VLM inference.
if not TRIO_INFERENCE_URL and not VLM_API_BASE and _has_local_trio_core():
    _host = os.environ.get("TRIO_HOST", "127.0.0.1")
    _port = os.environ.get("TRIO_PORT", "8000")
    # Bind-all address isn't routable; use loopback instead.
    if _host == "0.0.0.0":
        _host = "127.0.0.1"
    TRIO_INFERENCE_URL = f"http://{_host}:{_port}"
    logger.info("Auto-derived TRIO_INFERENCE_URL=%s from TRIO_HOST/TRIO_PORT", TRIO_INFERENCE_URL)

# Fallback so the OpenAI path still has a usable base URL.
if not VLM_API_BASE:
    VLM_API_BASE = "http://localhost:8899/v1"


def _use_trio_core() -> bool:
    """Return True if we should use trio-core's native inference API."""
    return bool(TRIO_INFERENCE_URL)


def _strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks from Qwen3 output."""
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


def describe_frame(image_b64: str, prompt: str, max_tokens: int = 512,
                   temperature: float = 0.1) -> dict:
    """Send image to VLM and get description.

    Automatically routes to trio-core or OpenAI-compatible API.
    """
    if _use_trio_core():
        return _describe_trio_core(image_b64, prompt)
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


def _describe_openai(image_b64: str, prompt: str, max_tokens: int = 512,
                     temperature: float = 0.1) -> dict:
    """Call OpenAI-compatible /v1/chat/completions endpoint."""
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
        # Auto-detect API format: OpenAI (/v1) vs trio-core (/api/inference)
        if "/v1" in VLM_API_BASE:
            # OpenAI-compatible (rapid-mlx, DashScope, etc.)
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
        else:
            # trio-core inference API (Vast.ai, local trio-core)
            resp = httpx.post(
                f"{VLM_API_BASE}/api/inference/describe",
                json={"image_b64": image_b64, "prompt": prompt},
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            text = data.get("description", data.get("text", ""))

        text = _strip_thinking(text)

        latency = (time.time() - t0) * 1000
        logger.info("VLM describe (openai): %d chars, %.0fms, model=%s", len(text), latency, VLM_MODEL)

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


def detect_objects(image_b64: str) -> dict:
    """YOLO detection via trio-core /api/inference/detect endpoint."""
    inference_url = TRIO_INFERENCE_URL or os.environ.get("INFERENCE_URL", "http://localhost:8000")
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
