from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class StreamSessionResponse(BaseModel):
    session_id: str
    state: str
    provider_type: str
    source_url: str
    created_at: datetime
    activated_at: datetime | None = None
    closed_at: datetime | None = None
    analysis_attached: bool = False
    metadata: dict = Field(default_factory=dict)
    error: str | None = None


class CreateStreamSessionRequest(BaseModel):
    source_url: str
    provider_type: Literal["youtube", "rtsp"] | None = None
    auto_analyze: bool = False
    camera_id: str | None = None


class AttachAnalysisRequest(BaseModel):
    camera_id: str | None = None
