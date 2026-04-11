"""Context Enrichment — parallel perception source alongside YOLO + V-JEPA.

Provides structured context to VLM for smarter scene understanding.
Context is assembled from multiple sources with provenance tracking.

Sources:
  - user:    provided during camera setup (scene_type, purpose, notes)
  - auto:    detected by system (location, timezone, scene classification)
  - api:     external APIs (weather, time)
  - knowledge: accumulated from Knowledge layer (regulars, patterns, trends)

Architecture:
  YOLO (objects) ─┐
  V-JEPA (change) ┼──► TRIGGER ──► VLM ──► Knowledge
  Context (this)  ─┘       ▲                    │
                           └────────────────────┘
                           feedback via Knowledge
"""

from cortex.context.builder import (
    build_context,
    format_context_for_insight,
    format_context_for_vlm,
    get_context,
)
from cortex.context.locations import CAMERA_LOCATIONS
from cortex.context.types import SCENE_DIRECTIVES, SCENE_PLUGINS, EnrichmentContext

__all__ = [
    "build_context",
    "format_context_for_vlm",
    "format_context_for_insight",
    "get_context",
    "EnrichmentContext",
    "SCENE_DIRECTIVES",
    "SCENE_PLUGINS",
    "CAMERA_LOCATIONS",
]
