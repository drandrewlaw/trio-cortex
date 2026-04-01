#!/usr/bin/env python3
"""E2E test: WHIP ingest → buffer fills → session active.

Requires a running Cortex server:
  TRIO_INFERENCE_URL=http://... python -m uvicorn "api.server:create_app" --factory --port 8000

Usage:
  python tests/e2e_whip_test.py [--server http://localhost:8000] [--duration 10]
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time

import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("e2e.whip")


async def run_whip_e2e(server: str, duration: int) -> bool:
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

    # Step 2: Create a synthetic video source
    # Use a test pattern generator via MediaPlayer if available,
    # otherwise create a minimal VideoStreamTrack
    pc = RTCPeerConnection()
    pc.addTransceiver("video", direction="sendonly")

    class ColorBarTrack(VideoStreamTrack):
        """Generates simple test frames."""
        kind = "video"

        async def recv(self):
            import numpy as np
            from av import VideoFrame

            pts, time_base = await self.next_timestamp()
            frame_data = np.zeros((720, 1280, 3), dtype=np.uint8)
            # Simple color pattern
            frame_data[:, :427, 0] = 255  # Red band
            frame_data[:, 427:854, 1] = 255  # Green band
            frame_data[:, 854:, 2] = 255  # Blue band
            frame = VideoFrame.from_ndarray(frame_data, format="bgr24")
            frame.pts = pts
            frame.time_base = time_base
            return frame

    video_track = ColorBarTrack()
    pc.addTrack(video_track)

    logger.info("Created RTCPeerConnection with test video track")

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


def main():
    parser = argparse.ArgumentParser(description="WHIP E2E test")
    parser.add_argument("--server", default="http://localhost:8000", help="Cortex server URL")
    parser.add_argument("--duration", type=int, default=10, help="Streaming duration in seconds")
    args = parser.parse_args()

    success = asyncio.run(run_whip_e2e(args.server, args.duration))
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
