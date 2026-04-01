from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import HTMLResponse

from api.stream_models import AttachAnalysisRequest, CreateStreamSessionRequest, StreamSessionResponse
from cortex.stream.exceptions import SessionNotFound
from cortex.stream.types import ProviderType, SessionState

router = APIRouter(prefix="/api/stream", tags=["stream"])

# Resolve path to the WHIP test page bundled in the tests directory
_TESTS_DIR = Path(__file__).parent.parent.parent / "tests"
_WHIP_TEST_PAGE = _TESTS_DIR / "whip-test.html"


@router.get("/test-page", response_class=HTMLResponse, include_in_schema=False)
async def whip_test_page() -> HTMLResponse:
    """Serve the browser-based WHIP test page. Development use only."""
    if not _WHIP_TEST_PAGE.is_file():
        raise HTTPException(status_code=404, detail="Test page not found")
    return HTMLResponse(_WHIP_TEST_PAGE.read_text())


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
        raise HTTPException(status_code=503, detail="Stream orchestrator not initialized")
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


@router.post("/whip", status_code=201)
async def whip_offer(request: Request) -> Response:
    content_type = request.headers.get("content-type", "").lower()
    if "application/sdp" not in content_type:
        raise HTTPException(status_code=400, detail="Content-Type must be application/sdp")

    body = await request.body()
    try:
        sdp_offer = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="SDP offer must be UTF-8") from exc

    if not sdp_offer.strip():
        raise HTTPException(status_code=400, detail="SDP offer body is empty")

    try:
        session, sdp_answer = await _orchestrator(request).create_whip_session(sdp_offer)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    settings = request.app.state.stream_settings
    location = str(request.url_for("whip_session_status", session_id=session.session_id))
    headers = {
        "Location": location,
        "ETag": f'"{session.session_id}"',
        "Accept-Post": "application/sdp",
    }
    if settings.webrtc_stun_server:
        headers["Link"] = f'<{settings.webrtc_stun_server}>; rel="ice-server"'
    return Response(
        content=sdp_answer,
        status_code=201,
        media_type="application/sdp",
        headers=headers,
    )


@router.options("/whip")
async def whip_options() -> Response:
    return Response(
        status_code=200,
        headers={
            "Accept-Post": "application/sdp",
            "Allow": "OPTIONS, POST",
        },
    )


@router.get("/whip/{session_id}", name="whip_session_status", response_model=StreamSessionResponse)
async def whip_session_status(session_id: str, request: Request) -> StreamSessionResponse:
    try:
        session = _orchestrator(request).get_session(session_id)
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail="WHIP session not found") from exc
    return _session_response(session)


@router.delete("/whip/{session_id}")
async def whip_session_delete(session_id: str, request: Request) -> Response:
    try:
        await _orchestrator(request).stop_session(session_id)
    except SessionNotFound:
        return Response(status_code=404)
    return Response(status_code=200)


@router.patch("/whip/{session_id}")
async def whip_session_patch(session_id: str, request: Request) -> Response:
    try:
        _orchestrator(request).get_session(session_id)
    except SessionNotFound:
        return Response(status_code=404)
    return Response(status_code=405)


@router.options("/whip/{session_id}")
async def whip_session_options(session_id: str) -> Response:
    del session_id
    return Response(
        status_code=200,
        headers={
            "Allow": "OPTIONS, GET, DELETE, PATCH",
        },
    )


@router.post("/sessions", status_code=201, response_model=StreamSessionResponse)
async def create_stream_session(
    request: CreateStreamSessionRequest,
    req: Request,
) -> StreamSessionResponse:
    try:
        provider_type = (
            ProviderType(request.provider_type)
            if request.provider_type is not None
            else None
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Unsupported provider_type") from exc

    session = await _orchestrator(req).create_session(
        request.source_url,
        provider_type=provider_type,
        auto_analyze=request.auto_analyze,
        camera_id=request.camera_id,
    )
    return _session_response(session)


@router.get("/sessions", response_model=list[StreamSessionResponse])
async def list_stream_sessions(req: Request) -> list[StreamSessionResponse]:
    return [_session_response(session) for session in _orchestrator(req).list_sessions()]


@router.get("/sessions/{session_id}", response_model=StreamSessionResponse)
async def get_stream_session(session_id: str, req: Request) -> StreamSessionResponse:
    try:
        session = _orchestrator(req).get_session(session_id)
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail="Stream session not found") from exc
    return _session_response(session)


@router.delete("/sessions/{session_id}", status_code=204)
async def delete_stream_session(session_id: str, req: Request) -> Response:
    try:
        await _orchestrator(req).stop_session(session_id)
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail="Stream session not found") from exc
    return Response(status_code=204)


@router.post("/sessions/{session_id}/analyze")
async def attach_analysis(session_id: str, body: AttachAnalysisRequest, req: Request):
    orchestrator = _orchestrator(req)
    task_id = await orchestrator.attach_analysis(session_id, body.camera_id)
    return {"attached": True, "pipeline_task_id": task_id}


@router.delete("/sessions/{session_id}/analyze")
async def detach_analysis(session_id: str, req: Request):
    orchestrator = _orchestrator(req)
    await orchestrator.detach_analysis(session_id)
    return {"detached": True}
