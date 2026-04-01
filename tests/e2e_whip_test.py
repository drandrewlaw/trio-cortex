#!/usr/bin/env python3
"""E2E test: WHIP ingest → buffer fills → session active.

The test fixture starts the Cortex app in a background thread and injects
the /api/stream/test-page route (serves whip-test.html) for browser testing.
Nothing from this file touches production code.

Usage:
  # Pytest (auto-starts server):
  pytest tests/e2e_whip_test.py -v -s

  # Against already-running server (skips server startup):
  pytest tests/e2e_whip_test.py -v -s --server http://myhost:8000 --no-start-server

  # CLI (auto-starts server, exits):
  python tests/e2e_whip_test.py [--port 8000] [--duration 15] [--video /path/to/video.mp4]
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import threading
import time
from pathlib import Path

import httpx

logger = logging.getLogger("e2e.whip")

_TESTS_DIR = Path(__file__).parent
_WHIP_TEST_HTML = _TESTS_DIR / "whip-test.html"

# Default test video: real surveillance clip with people and objects
_DEFAULT_VIDEO = Path(__file__).parent.parent.parent / "trio" / "eval" / "videos" / "real" / "ex000-abandon-package.mp4"


# ── App server fixture ────────────────────────────────────────────────────────

def _build_app():
    """Create the Cortex FastAPI app and inject the test-only /test-page route."""
    from fastapi.responses import HTMLResponse
    from api.server import create_app

    app = create_app()

    @app.get("/api/stream/test-page", response_class=HTMLResponse, include_in_schema=False)
    async def _whip_test_page() -> HTMLResponse:
        return HTMLResponse(_WHIP_TEST_HTML.read_text())

    return app


def _start_server_thread(port: int) -> threading.Thread:
    """Start the Cortex app in a daemon thread. Returns after the server is accepting requests."""
    import uvicorn

    app = _build_app()
    config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait until server is ready
    deadline = time.time() + 15
    while time.time() < deadline:
        try:
            import urllib.request
            urllib.request.urlopen(f"http://localhost:{port}/health", timeout=1)
            return thread
        except Exception:
            time.sleep(0.3)

    raise RuntimeError(f"Server on port {port} did not start within 15s")


# ── Video resolution ──────────────────────────────────────────────────────────

def _find_test_video(video_path: str | None) -> str | None:
    if video_path and os.path.isfile(video_path):
        return video_path
    candidates = [
        str(_DEFAULT_VIDEO),
        os.path.expanduser("~/iotex/trio/eval/videos/real/ex000-abandon-package.mp4"),
        os.path.expanduser("~/iotex/trio/eval/videos/real/ex013-enter-vehicle.mp4"),
    ]
    return next((c for c in candidates if os.path.isfile(c)), None)


# ── Core E2E logic ────────────────────────────────────────────────────────────

async def run_whip_e2e(server: str, duration: int, video_path: str | None = None) -> bool:
    """Publish video via WHIP, verify buffer fills. Returns True on success."""
    try:
        from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
        from aiortc.contrib.media import MediaPlayer
    except ImportError:
        logger.error("aiortc not installed. Run: pip install aiortc")
        return False

    whip_url = f"{server}/api/stream/whip"
    health_url = f"{server}/api/stream/health"

    async with httpx.AsyncClient(timeout=5) as client:
        resp = await client.get(f"{server}/health")
        assert resp.status_code == 200, f"Server not healthy: {resp.text}"
        logger.info("Server healthy")
        health = (await client.get(health_url)).json()
        logger.info("Stream health: %s", health)

    # Video source
    resolved_video = _find_test_video(video_path)
    pc = RTCPeerConnection()
    pc.addTransceiver("video", direction="sendonly")
    player = None

    if resolved_video:
        logger.info("Using real video: %s", resolved_video)
        player = MediaPlayer(resolved_video, loop=True)
        if player.video:
            pc.addTrack(player.video)
        else:
            resolved_video = None

    if not resolved_video:
        logger.info("Using synthetic video (no real video found)")

        class _ColorBarTrack(VideoStreamTrack):
            kind = "video"
            async def recv(self):
                import numpy as np
                from av import VideoFrame
                pts, time_base = await self.next_timestamp()
                frame = VideoFrame.from_ndarray(
                    np.full((480, 640, 3), [0, 128, 255], dtype="uint8"), format="bgr24"
                )
                frame.pts, frame.time_base = pts, time_base
                return frame

        pc.addTrack(_ColorBarTrack())

    # SDP offer
    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)
    if pc.iceGatheringState != "complete":
        done = asyncio.Event()
        pc.on("icegatheringstatechange", lambda: done.set() if pc.iceGatheringState == "complete" else None)
        try:
            await asyncio.wait_for(done.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            logger.warning("ICE gathering timed out")
    logger.info("SDP offer ready (%d bytes)", len(pc.localDescription.sdp))

    # POST WHIP offer
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(
            whip_url,
            content=pc.localDescription.sdp,
            headers={"Content-Type": "application/sdp"},
        )
        if resp.status_code != 201:
            logger.error("WHIP POST failed: %d %s", resp.status_code, resp.text)
            await pc.close()
            return False
        session_url = resp.headers.get("location", "")
        logger.info("WHIP session: %s", session_url)
        await pc.setRemoteDescription(
            RTCSessionDescription(sdp=resp.text, type="answer")
        )

    # Wait for ICE
    connected = asyncio.Event()
    pc.on("iceconnectionstatechange", lambda: connected.set() if pc.iceConnectionState == "connected" else None)
    try:
        await asyncio.wait_for(connected.wait(), timeout=10.0)
        logger.info("ICE connected")
    except asyncio.TimeoutError:
        logger.warning("ICE timed out (state: %s)", pc.iceConnectionState)

    # Stream and poll buffer
    logger.info("Streaming for %ds...", duration)
    start, max_buffer = time.time(), 0
    session_id = session_url.rstrip("/").rsplit("/", 1)[-1] if session_url else None
    while time.time() - start < duration:
        await asyncio.sleep(2)
        async with httpx.AsyncClient(timeout=5) as client:
            h = (await client.get(health_url)).json()
        buf = h.get("buffer_usage_bytes", 0)
        max_buffer = max(max_buffer, buf)
        logger.info("[%.0fs] buffer=%d bytes, sessions=%d", time.time() - start, buf, h.get("active_sessions", 0))

    # Verify frame decode works — attach analysis and check it starts
    frame_decoded = False
    if session_id and max_buffer > 0:
        analyze_url = f"{server}/api/stream/sessions/{session_id}/analyze"
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(analyze_url, json={"camera_id": "whip_e2e_test"})
            if resp.status_code == 200:
                logger.info("Analysis attached, waiting for frame decode...")
                # Give the analysis bridge time to call get_frame() at least once
                await asyncio.sleep(5)
                # Check session is still active (analysis didn't crash)
                resp = await client.get(f"{server}/api/stream/sessions/{session_id}")
                if resp.status_code == 200:
                    sess = resp.json()
                    frame_decoded = sess.get("analysis_attached", False)
                    logger.info("Session after analysis: state=%s analysis_attached=%s",
                                sess.get("state"), frame_decoded)
                # Detach analysis
                await client.delete(analyze_url)
            else:
                logger.warning("Attach analysis failed: %d %s", resp.status_code, resp.text)

    # Cleanup
    if session_url:
        full = f"{server}{session_url}" if session_url.startswith("/") else session_url
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.delete(full)
            logger.info("DELETE → %d", r.status_code)
    await pc.close()

    if max_buffer > 0:
        logger.info("PASS: max buffer = %d bytes, frame_decoded = %s", max_buffer, frame_decoded)
        return True
    logger.error("FAIL: buffer never received data")
    return False


# ── pytest entry point ────────────────────────────────────────────────────────

def test_whip_e2e(request) -> None:
    """E2E test: publish real video via WHIP, verify buffer fills.

    By default starts the Cortex app in-process on --port (default 8000).
    Pass --no-start-server to test against an already-running server.

    Examples:
        pytest tests/e2e_whip_test.py -v -s
        pytest tests/e2e_whip_test.py -v -s --no-start-server --server http://host:8000
        pytest tests/e2e_whip_test.py -v -s --e2e-video /path/to/video.mp4
    """
    import pytest

    no_start = request.config.getoption("--no-start-server", default=False)
    server = request.config.getoption("--server", default="http://localhost:8000")
    port = int(server.rstrip("/").rsplit(":", 1)[-1]) if ":" in server.rsplit("/", 1)[-1] else 8000
    duration = request.config.getoption("--e2e-duration", default=15)
    video = request.config.getoption("--e2e-video", default=None)

    if no_start:
        try:
            import urllib.request
            urllib.request.urlopen(f"{server}/health", timeout=2)
        except Exception:
            pytest.skip(f"--no-start-server set but no server at {server}")
    else:
        _start_server_thread(port)
        logger.info("App started on port %d", port)

    success = asyncio.run(run_whip_e2e(server, duration, video))
    assert success, "WHIP E2E failed — buffer never received data"


# ── CLI entry point ───────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="WHIP E2E test (starts its own server)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--duration", type=int, default=15)
    parser.add_argument("--video", default=None)
    args = parser.parse_args()

    _start_server_thread(args.port)
    logger.info("App started on port %d — test page: http://localhost:%d/api/stream/test-page", args.port, args.port)

    success = asyncio.run(run_whip_e2e(f"http://localhost:{args.port}", args.duration, args.video))
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
