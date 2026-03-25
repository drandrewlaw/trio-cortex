"""LLM-based entity extraction — MiroFish-inspired GraphRAG approach.

Instead of regex pattern matching, uses Gemini to extract structured
entities and relationships from event descriptions in a single pass.

Much more accurate than regex, but costs ~$0.001/event.
"""

from __future__ import annotations

import json
import os
import logging

logger = logging.getLogger("trio.kg.llm")

EXTRACTION_PROMPT = """\
Extract structured entities and relationships from this camera event description.

Event: "{description}"
Camera: {camera_name}
Time: {timestamp}

Return ONLY valid JSON with this structure:
{{
  "persons": [
    {{
      "attire": "business|casual|uniform|athletic|unknown",
      "items": ["laptop", "bag", "phone", "badge", "coffee", "food"],
      "age_group": "young|middle_aged|elderly|unknown",
      "gender": "male|female|unknown",
      "drink_size": "tall|grande|venti|none",
      "has_badge": true/false,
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
  "security_relevant": true/false,
  "sentiment": "normal|suspicious|urgent|routine",
  "relationships": [
    {{
      "subject": "person_0",
      "relation": "tailgated|escorted|accompanied|served|blocked",
      "object": "person_1|door|gate|camera"
    }}
  ]
}}"""


async def extract_with_llm(event: dict) -> dict | None:
    """Extract entities using Gemini. Returns structured dict or None on failure."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        return None

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        prompt = EXTRACTION_PROMPT.format(
            description=event.get("description", ""),
            camera_name=event.get("camera_name", ""),
            timestamp=event.get("timestamp", ""),
        )

        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
            config={"temperature": 0.1, "max_output_tokens": 512},
        )

        text = (response.text or "").strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:text.rfind("```")]

        return json.loads(text.strip())

    except Exception as e:
        logger.warning("LLM extraction failed: %s", e)
        return None


async def batch_extract(events: list[dict], max_events: int = 50) -> list[dict]:
    """Extract entities from a batch of events using LLM.

    Processes up to max_events to control cost (~$0.001/event).
    Returns list of {event_id, extraction} dicts.
    """
    import asyncio

    results = []
    # Process in batches of 5 for concurrency
    for i in range(0, min(len(events), max_events), 5):
        batch = events[i:i+5]
        tasks = [extract_with_llm(e) for e in batch]
        extractions = await asyncio.gather(*tasks)
        for event, extraction in zip(batch, extractions):
            if extraction:
                results.append({
                    "event_id": event.get("id", ""),
                    "timestamp": event.get("timestamp", ""),
                    "camera_name": event.get("camera_name", ""),
                    "raw_description": event.get("description", ""),
                    "extraction": extraction,
                })

    return results
