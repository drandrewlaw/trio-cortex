"""Local LLM entity extraction via rapid-mlx (OpenAI-compatible API).

Uses Qwen3.5-9B running on rapid-mlx (port 8002) for structured
entity extraction from camera event descriptions. Zero cost, ~1s/event.
"""

from __future__ import annotations

import json
import logging
import httpx

logger = logging.getLogger("cortex.kg.local")

RAPID_MLX_URL = "http://localhost:8002/v1/chat/completions"
MODEL = "mlx-community/Qwen3.5-9B-4bit"

EXTRACTION_PROMPT = """\
Extract structured entities from this camera event description. Return ONLY valid JSON, no explanation.

Event: "{description}"
Camera: {camera_name}
Time: {timestamp}

JSON format:
{{
  "persons": [
    {{
      "attire": "business|casual|uniform|athletic|unknown",
      "items": [],
      "age_group": "young|middle_aged|elderly|unknown",
      "gender": "male|female|unknown",
      "drink_size": "tall|grande|venti|none",
      "has_badge": false,
      "role": "employee|visitor|contractor|security|delivery|customer|unknown"
    }}
  ],
  "vehicles": [
    {{
      "type": "car|suv|truck|van|motorcycle",
      "color": "",
      "brand": ""
    }}
  ],
  "action": "entering|exiting|ordering|sitting|standing|walking|tailgating|patrol|delivery|propped_door|unauthorized|observed",
  "security_relevant": false
}}"""


async def extract_one(
    event: dict, client: httpx.AsyncClient | None = None
) -> dict | None:
    """Extract entities from one event using local Qwen3.5."""
    should_close = False
    if client is None:
        client = httpx.AsyncClient(timeout=30.0)
        should_close = True

    try:
        prompt = EXTRACTION_PROMPT.format(
            description=event.get("description", ""),
            camera_name=event.get("camera_name", ""),
            timestamp=event.get("timestamp", ""),
        )

        resp = await client.post(
            RAPID_MLX_URL,
            json={
                "model": MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a JSON entity extractor. Output valid JSON only.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.1,
                "max_tokens": 1024,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        resp.raise_for_status()
        data = resp.json()

        text = data["choices"][0]["message"]["content"]
        # Qwen3.5 outputs thinking text then JSON — find all JSON blocks and pick the best one
        import re

        blocks = re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text)
        # Try each block (skip empty {}), return the first valid one with actual data
        for block in blocks:
            try:
                parsed = json.loads(block)
                if parsed and len(parsed) > 1:  # skip empty {} or trivial blocks
                    return parsed
            except json.JSONDecodeError:
                continue
        return None

    except Exception as e:
        logger.warning("Local extraction failed for %s: %s", event.get("id", "?"), e)
        return None

    finally:
        if should_close:
            await client.aclose()


async def batch_extract(events: list[dict], max_events: int = 100) -> list[dict]:
    """Extract entities from a batch of events using local Qwen3.5.

    Processes sequentially (local model, single GPU).
    ~1s/event → 100 events in ~2 minutes.
    """
    results = []
    async with httpx.AsyncClient(timeout=30.0) as client:
        for i, event in enumerate(events[:max_events]):
            extraction = await extract_one(event, client)
            if extraction:
                results.append(
                    {
                        "event_id": event.get("id", ""),
                        "timestamp": event.get("timestamp", ""),
                        "camera_name": event.get("camera_name", ""),
                        "raw_description": event.get("description", ""),
                        "extraction": extraction,
                    }
                )
            if (i + 1) % 10 == 0:
                logger.info(
                    "Extracted %d/%d events", i + 1, min(len(events), max_events)
                )

    return results
