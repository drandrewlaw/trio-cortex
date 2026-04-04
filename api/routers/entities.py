"""Entities API router — user labeling + entity queries.

Endpoints:
  GET  /api/entities?camera_id=xxx  — list tracked entities for a camera
  GET  /api/entities/{entity_id}    — get a single entity
  POST /api/entities/{entity_id}/label — set user label on an entity
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from api.routers.auth import require_bearer_auth
from cortex.entity_tracker import EntityTracker

logger = logging.getLogger(__name__)

router = APIRouter(tags=["entities"], dependencies=[Depends(require_bearer_auth)])

# Shared entity tracker instance (lazy init)
_entity_tracker: EntityTracker | None = None


def _get_tracker() -> EntityTracker:
    """Get or create the shared EntityTracker instance."""
    global _entity_tracker
    if _entity_tracker is None:
        mem_dir = os.environ.get(
            "TRIO_MEMORY_DIR",
            str(Path(__file__).parent.parent.parent / "memory_store"),
        )
        _entity_tracker = EntityTracker(mem_dir)
    return _entity_tracker


# ── Models ──────────────────────────────────────────────────────────────────


class EntityOut(BaseModel):
    """Response model for a tracked entity."""

    entity_id: str
    camera_id: str
    entity_type: str
    appearance_key: str
    user_label: str | None = None
    display_name: str
    spatial_cluster: list[float]
    first_seen: str
    last_seen: str
    times_seen: int
    is_regular: bool
    confidence: float
    notes: str = ""
    visit_count: int = 0


class EntityList(BaseModel):
    """Response model for entity list."""

    entities: list[EntityOut]
    total: int


class LabelRequest(BaseModel):
    """Request body for labeling an entity."""

    label: str = Field(..., description="User-assigned name (e.g. 'MY_CAR')")
    notes: str = Field("", description="Optional notes (e.g. 'Family Tesla')")


class LabelResponse(BaseModel):
    """Response after labeling an entity."""

    entity_id: str
    display_name: str
    user_label: str | None
    notes: str


# ── Endpoints ───────────────────────────────────────────────────────────────


@router.get("/api/entities", response_model=EntityList)
async def list_entities(
    camera_id: str | None = Query(None, description="Filter by camera ID"),
    regular_only: bool = Query(
        False, description="Only return regular entities (seen >= 5 times)"
    ),
):
    """List all tracked entities, optionally filtered by camera."""
    tracker = _get_tracker()

    if regular_only and camera_id:
        entities = tracker.get_regulars(camera_id)
    else:
        entities = tracker.get_entities(camera_id)

    out = [
        EntityOut(
            entity_id=e.entity_id,
            camera_id=e.camera_id,
            entity_type=e.entity_type,
            appearance_key=e.appearance_key,
            user_label=e.user_label,
            display_name=e.display_name,
            spatial_cluster=list(e.spatial_cluster),
            first_seen=e.first_seen,
            last_seen=e.last_seen,
            times_seen=e.times_seen,
            is_regular=e.is_regular,
            confidence=e.confidence,
            notes=e.notes,
            visit_count=len(e.visit_timestamps),
        )
        for e in entities
    ]

    return EntityList(entities=out, total=len(out))


@router.get("/api/entities/{entity_id}", response_model=EntityOut)
async def get_entity(entity_id: str):
    """Get a single tracked entity by ID."""
    tracker = _get_tracker()
    entity = tracker.get_entity(entity_id)
    if not entity:
        raise HTTPException(status_code=404, detail=f"Entity {entity_id} not found")

    return EntityOut(
        entity_id=entity.entity_id,
        camera_id=entity.camera_id,
        entity_type=entity.entity_type,
        appearance_key=entity.appearance_key,
        user_label=entity.user_label,
        display_name=entity.display_name,
        spatial_cluster=list(entity.spatial_cluster),
        first_seen=entity.first_seen,
        last_seen=entity.last_seen,
        times_seen=entity.times_seen,
        is_regular=entity.is_regular,
        confidence=entity.confidence,
        notes=entity.notes,
        visit_count=len(entity.visit_timestamps),
    )


@router.post("/api/entities/{entity_id}/label", response_model=LabelResponse)
async def label_entity(entity_id: str, req: LabelRequest):
    """Set a user label on an entity.

    When set, the display_name will use the user label instead of
    the auto-generated appearance key.
    """
    tracker = _get_tracker()
    entity = tracker.set_label(entity_id, req.label, req.notes)
    if not entity:
        raise HTTPException(status_code=404, detail=f"Entity {entity_id} not found")

    return LabelResponse(
        entity_id=entity.entity_id,
        display_name=entity.display_name,
        user_label=entity.user_label,
        notes=entity.notes,
    )
