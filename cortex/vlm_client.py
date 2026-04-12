"""VLM Client — trio-core inference service.

Routes all vision-language model requests to the trio-core HTTP service
at TRIO_INFERENCE_URL (default: http://localhost:11565).

Config via env var:
  TRIO_INFERENCE_URL=http://host:11565
"""

from __future__ import annotations

import logging
import re
import time

import httpx

from cortex.config import get_config

logger = logging.getLogger("cortex.vlm")


def _strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


def describe_frame(
    image_b64: str, prompt: str, max_tokens: int = 512, temperature: float = 0.1
) -> dict:
    cfg = get_config()
    t0 = time.time()
    try:
        resp = httpx.post(
            f"{cfg.trio_inference_url}/api/inference/describe",
            json={"image_b64": image_b64, "prompt": prompt},
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()

        text = data.get("text", data.get("description", ""))
        text = _strip_thinking(text)
        latency = (time.time() - t0) * 1000
        logger.info("VLM describe: %d chars, %.0fms", len(text), latency)

        return {
            "text": text,
            "latency_ms": latency,
            "model": data.get("model", "trio-core"),
            "usage": data.get("usage", {}),
        }
    except Exception as e:
        latency = (time.time() - t0) * 1000
        logger.error("VLM describe failed (%.0fms): %s", latency, e)
        return {
            "text": "ERROR: VLM inference failed",
            "latency_ms": latency,
            "model": "trio-core",
            "error": type(e).__name__,
        }
