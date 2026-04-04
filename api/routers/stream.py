from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from starlette.requests import ClientDisconnect

from api.routers.auth import (
    require_auth,
    require_api_key_auth,
    get_tenant_camera_ids,
)
from api.stream_models import (
    AttachAnalysisRequest,
    CreateStreamSessionRequest,
    StreamSessionResponse,
)
from cortex.stream.exceptions import CameraIngestConflict, SessionNotFound
from cortex.stream.types import ProviderType, SessionState

router = APIRouter(prefix="/api/stream", tags=["stream"])
logger = logging.getLogger(__name__)


def _session_response(session) -> StreamSessionResponse:
    return StreamSessionResponse(
        session_id=session.session_id,
        state=session.state.value,
        provider_type=session.provider_type.value,
        source_url=session.source_url,
        created_at=session.created_at,
        activated_at=session.activated_at,
        closed_at=session.closed_at,
        analysis_attached=bool(session.analysis_job_ids),
        metadata=session.metadata,
        error=session.error,
    )


def _orchestrator(request: Request):
    orchestrator = getattr(request.app.state, "stream_orchestrator", None)
    if orchestrator is None:
        raise HTTPException(
            status_code=503, detail="Stream orchestrator not initialized"
        )
    return orchestrator


@router.get("/health")
async def stream_health(req: Request) -> dict[str, object]:
    manager = getattr(req.app.state, "stream_manager", None)
    if manager is None:
        return {"status": "not_initialized", "active_sessions": 0}
    sessions = manager.list_sessions()

    providers: dict[str, dict[str, int]] = {}
    total_buffer = 0
    active_sessions = 0

    for session in sessions:
        provider_key = session.provider_type.value
        provider_entry = providers.setdefault(provider_key, {"active_sessions": 0})
        if session.state == SessionState.ACTIVE:
            provider_entry["active_sessions"] += 1
            active_sessions += 1
        if session.media_buffer is not None:
            total_buffer += session.media_buffer.snapshot()[0]

    return {
        "status": "healthy",
        "active_sessions": active_sessions,
        "total_sessions": len(sessions),
        "providers": providers,
        "buffer_usage_bytes": total_buffer,
    }


async def _require_camera_ingest_access(request: Request, camera_id: str) -> None:
    try:
        require_api_key_auth(
            request.headers.get("authorization"),
            request.headers.get("x-api-key"),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=401, detail="Missing or invalid X-API-Key header"
        ) from exc

    store = getattr(request.app.state, "event_store", None)
    if store is None:
        raise HTTPException(status_code=503, detail="Event store not initialized")

    cameras = await store.list_cameras()
    if not any(cam["id"] == camera_id for cam in cameras):
        raise HTTPException(status_code=404, detail=f"Camera {camera_id} not found")

    allowed_ids = await get_tenant_camera_ids(request, store)
    if allowed_ids is not None and camera_id not in allowed_ids:
        raise HTTPException(
            status_code=403, detail=f"Camera {camera_id} not allowed for this token"
        )


@router.post("/ingest/{camera_id}", status_code=204)
async def ingest_camera_stream(camera_id: str, request: Request) -> Response:
    content_type = request.headers.get("content-type", "").lower()
    if "video/mp2t" not in content_type:
        raise HTTPException(status_code=415, detail="Content-Type must be video/mp2t")

    await _require_camera_ingest_access(request, camera_id)
    client_host = request.client.host if request.client is not None else "unknown"
    logger.info(
        "Accepted HTTP MPEG-TS ingest request for camera %s from %s (content_type=%s)",
        camera_id,
        client_host,
        content_type or "unknown",
    )
    try:
        await _orchestrator(request).ingest_http_mpegts(camera_id, request)
    except CameraIngestConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (TimeoutError, ClientDisconnect):
        # Idle timeout and abrupt client disconnect are normal ingest teardown paths.
        pass

    return Response(status_code=204)


@router.post("/sessions", status_code=201, response_model=StreamSessionResponse)
async def create_stream_session(
    request: CreateStreamSessionRequest,
    req: Request,
    _user: dict = Depends(require_auth),
) -> StreamSessionResponse:
    try:
        provider_type = (
            ProviderType(request.provider_type)
            if request.provider_type is not None
            else None
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail="Unsupported provider_type"
        ) from exc

    session = await _orchestrator(req).create_session(
        request.source_url,
        provider_type=provider_type,
        auto_analyze=request.auto_analyze,
        camera_id=request.camera_id,
    )
    return _session_response(session)


@router.get("/sessions", response_model=list[StreamSessionResponse])
async def list_stream_sessions(
    req: Request, _user: dict = Depends(require_auth)
) -> list[StreamSessionResponse]:
    return [
        _session_response(session) for session in _orchestrator(req).list_sessions()
    ]


@router.get("/sessions/{session_id}", response_model=StreamSessionResponse)
async def get_stream_session(
    session_id: str,
    req: Request,
    _user: dict = Depends(require_auth),
) -> StreamSessionResponse:
    try:
        session = _orchestrator(req).get_session(session_id)
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail="Stream session not found") from exc
    return _session_response(session)


@router.delete("/sessions/{session_id}", status_code=204)
async def delete_stream_session(
    session_id: str,
    req: Request,
    _user: dict = Depends(require_auth),
) -> Response:
    try:
        await _orchestrator(req).stop_session(session_id)
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail="Stream session not found") from exc
    return Response(status_code=204)


@router.post("/sessions/{session_id}/analyze")
async def attach_analysis(
    session_id: str,
    body: AttachAnalysisRequest,
    req: Request,
    _user: dict = Depends(require_auth),
):
    orchestrator = _orchestrator(req)
    task_id = await orchestrator.attach_analysis(session_id, body.camera_id)
    return {"attached": True, "pipeline_task_id": task_id}


@router.delete("/sessions/{session_id}/analyze")
async def detach_analysis(
    session_id: str, req: Request, _user: dict = Depends(require_auth)
):
    orchestrator = _orchestrator(req)
    await orchestrator.detach_analysis(session_id)
    return {"detached": True}
