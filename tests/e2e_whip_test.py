#!/usr/bin/env python3
"""E2E test: WHIP ingest → buffer fills → session active.

Uses a real video file from the Trio eval set for realistic H.264 testing.

Requires a running Cortex server:
  TRIO_INFERENCE_URL=http://... python -m uvicorn "api.server:create_app" --factory --port 8000

Usage:
  python tests/e2e_whip_test.py [--server http://localhost:8000] [--duration 10]
  python tests/e2e_whip_test.py --video /path/to/video.mp4
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time

import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("e2e.whip")

# Default test video: real surveillance clip with people and objects
_DEFAULT_VIDEO = os.path.join(
    os.path.dirname(__file__), "..", "..", "trio", "eval", "videos", "real",
    "ex000-abandon-package.mp4",
)


def _find_test_video(video_path: str | None) -> str | None:
    """Resolve a test video path, falling back to known locations."""
    if video_path and os.path.isfile(video_path):
        return video_path

    candidates = [
        os.path.normpath(_DEFAULT_VIDEO),
        os.path.expanduser("~/iotex/trio/eval/videos/real/ex000-abandon-package.mp4"),
        os.path.expanduser("~/iotex/trio/eval/videos/real/ex013-enter-vehicle.mp4"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


async def run_whip_e2e(server: str, duration: int, video_path: str | None = None) -> bool:
    """Run a WHIP E2E test using aiortc as a client. Returns True on success."""
    try:
        from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
        from aiortc.contrib.media import MediaPlayer
    except ImportError:
        logger.error("aiortc not installed. Run: pip install aiortc")
        return False

    whip_url = f"{server}/api/stream/whip"
    health_url = f"{server}/api/stream/health"

    # Step 1: Check server is up
    async with httpx.AsyncClient(timeout=5) as client:
        resp = await client.get(f"{server}/health")
        assert resp.status_code == 200, f"Server not healthy: {resp.text}"
        logger.info("Server healthy")

        resp = await client.get(health_url)
        health = resp.json()
        logger.info("Stream health: %s", health)

    # Step 2: Create video source — prefer real video, fall back to synthetic
    resolved_video = _find_test_video(video_path)

    pc = RTCPeerConnection()
    pc.addTransceiver("video", direction="sendonly")
    player = None

    if resolved_video:
        logger.info("Using real video: %s", resolved_video)
        # MediaPlayer loops the video file, outputting H.264 frames
        player = MediaPlayer(resolved_video, loop=True)
        if player.video:
            pc.addTrack(player.video)
        else:
            logger.warning("MediaPlayer has no video track, falling back to synthetic")
            resolved_video = None

    if not resolved_video:
        logger.info("Using synthetic color bar video (no real video found)")

        class ColorBarTrack(VideoStreamTrack):
            """Generates simple test frames."""
            kind = "video"

            async def recv(self):
                import numpy as np
                from av import VideoFrame

                pts, time_base = await self.next_timestamp()
                frame_data = np.zeros((480, 640, 3), dtype=np.uint8)
                frame_data[:, :213, 0] = 255
                frame_data[:, 213:426, 1] = 255
                frame_data[:, 426:, 2] = 255
                frame = VideoFrame.from_ndarray(frame_data, format="bgr24")
                frame.pts = pts
                frame.time_base = time_base
                return frame

        pc.addTrack(ColorBarTrack())

    logger.info("Created RTCPeerConnection with video track")

    # Step 3: Create SDP offer
    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)

    # Wait for ICE gathering
    if pc.iceGatheringState != "complete":
        gathering_done = asyncio.Event()
        pc.on("icegatheringstatechange", lambda: gathering_done.set() if pc.iceGatheringState == "complete" else None)
        try:
            await asyncio.wait_for(gathering_done.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            logger.warning("ICE gathering timed out, proceeding anyway")

    sdp_offer = pc.localDescription.sdp
    logger.info("SDP offer created (%d bytes)", len(sdp_offer))

    # Step 4: POST WHIP offer
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(
            whip_url,
            content=sdp_offer,
            headers={"Content-Type": "application/sdp"},
        )
        if resp.status_code != 201:
            logger.error("WHIP POST failed: %d %s", resp.status_code, resp.text)
            await pc.close()
            return False

        session_url = resp.headers.get("location", "")
        sdp_answer = resp.text
        logger.info("WHIP session created: %s (%d byte answer)", session_url, len(sdp_answer))

    # Step 5: Set remote description
    await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp_answer, type="answer"))
    logger.info("Remote description set, waiting for connection...")

    # Step 6: Wait for ICE connection
    connected = asyncio.Event()
    pc.on("iceconnectionstatechange", lambda: connected.set() if pc.iceConnectionState == "connected" else None)
    try:
        await asyncio.wait_for(connected.wait(), timeout=10.0)
        logger.info("ICE connected!")
    except asyncio.TimeoutError:
        logger.warning("ICE connection timed out (state: %s)", pc.iceConnectionState)

    # Step 7: Stream for requested duration, checking buffer fills
    logger.info("Streaming for %d seconds...", duration)
    start = time.time()
    max_buffer = 0
    while time.time() - start < duration:
        await asyncio.sleep(2)
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(health_url)
            health = resp.json()
            buf = health.get("buffer_usage_bytes", 0)
            active = health.get("active_sessions", 0)
            max_buffer = max(max_buffer, buf)
            elapsed = time.time() - start
            logger.info("[%.0fs] buffer=%d bytes, active_sessions=%d", elapsed, buf, active)

    # Step 8: Cleanup — delete WHIP session
    if session_url:
        full_url = f"{server}{session_url}" if session_url.startswith("/") else session_url
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.delete(full_url)
            logger.info("DELETE %s → %d", full_url, resp.status_code)

    await pc.close()
    logger.info("PeerConnection closed")

    # Step 9: Verdict
    if max_buffer > 0:
        logger.info("PASS: buffer received %d bytes max", max_buffer)
        return True
    else:
        logger.error("FAIL: buffer never received data (max_buffer=0)")
        return False


def _server_is_running(server: str) -> bool:
    """Return True if a Cortex server is reachable at the given URL."""
    try:
        import urllib.request
        urllib.request.urlopen(f"{server}/health", timeout=2)
        return True
    except Exception:
        return False


# ── pytest entry point ────────────────────────────────────────────────────────

def test_whip_e2e(request) -> None:
    """E2E test: publish a real video via WHIP and verify the buffer fills.

    Skipped automatically when no Cortex server is running.

    Run manually:
        pytest tests/e2e_whip_test.py -v -s
        pytest tests/e2e_whip_test.py -v -s --server http://myserver:8000
        pytest tests/e2e_whip_test.py -v -s --e2e-duration 30 --e2e-video /path/to/video.mp4
    """
    import pytest

    server = request.config.getoption("--server", default="http://localhost:8000")
    duration = request.config.getoption("--e2e-duration", default=15)
    video = request.config.getoption("--e2e-video", default=None)

    if not _server_is_running(server):
        pytest.skip(f"No Cortex server running at {server}")

    success = asyncio.run(run_whip_e2e(server, duration, video))
    assert success, "WHIP E2E test failed — buffer never received data"


def main():
    parser = argparse.ArgumentParser(description="WHIP E2E test")
    parser.add_argument("--server", default="http://localhost:8000", help="Cortex server URL")
    parser.add_argument("--duration", type=int, default=15, help="Streaming duration in seconds")
    parser.add_argument("--video", default=None, help="Path to video file (default: auto-detect)")
    args = parser.parse_args()

    success = asyncio.run(run_whip_e2e(args.server, args.duration, args.video))
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
