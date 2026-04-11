"""Smart camera capture — Reolink motion API + RTSP frame grab.

Instead of blind polling, uses the camera's built-in motion detection:
1. Poll Reolink API for motion state (~50ms)
2. Only grab frame when motion detected
3. Falls back to periodic capture if API unavailable

Also handles RTSP proxy for Tailscale environments.
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile

import httpx
import numpy as np
from PIL import Image

logger = logging.getLogger("cortex.capture")


class SmartCapture:
    """Motion-triggered frame capture from Reolink cameras."""

    def __init__(
        self,
        camera_ip: str,
        username: str,
        password: str,
        rtsp_url: str,
        proxy_url: str | None = None,
    ):
        self.camera_ip = camera_ip
        self.username = username
        self.password = password
        self.rtsp_url = rtsp_url
        self.proxy_url = proxy_url or rtsp_url
        self._motion_api_available = True
        self._motion_api_failures = 0
        self._motion_api_retry_at = 0
        self._last_motion_check = 0
        self._consecutive_no_motion = 0

    async def has_motion(self) -> bool:
        """Check camera's built-in motion detection via HTTP API."""
        if not self._motion_api_available:
            # Retry periodically (every 5 minutes)
            import time

            if time.monotonic() > self._motion_api_retry_at:
                self._motion_api_available = True
                logger.info("Retrying motion API...")
            else:
                return True  # fallback: assume motion

        try:
            url = (
                f"http://{self.camera_ip}/api.cgi?cmd=GetMdState"
                f"&user={self.username}&password={self.password}"
            )

            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(url)
                data = resp.json()

                # Reolink returns: [{"cmd":"GetMdState","code":0,"value":{"state":0}}]
                if isinstance(data, list) and len(data) > 0:
                    state = data[0].get("value", {}).get("state", 0)
                    has = state == 1
                    if has:
                        self._consecutive_no_motion = 0
                    else:
                        self._consecutive_no_motion += 1
                    return has

            return True  # if parse fails, assume motion
        except Exception as e:
            import time as _time

            self._motion_api_failures += 1
            if self._motion_api_failures > 3:
                self._motion_api_available = False
                self._motion_api_retry_at = _time.monotonic() + 300  # retry in 5 min
                logger.warning(
                    "Motion API disabled after %d failures, retry in 5min",
                    self._motion_api_failures,
                )
            else:
                logger.debug(
                    "Motion API failed (%d/3): %s", self._motion_api_failures, e
                )
            return True  # fallback

    async def capture_frame(self) -> tuple[bytes | None, np.ndarray | None]:
        """Capture a single JPEG frame via RTSP."""
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            p = tmp.name
        try:
            proc = await asyncio.create_subprocess_exec(
                "ffmpeg",
                "-y",
                "-rtsp_transport",
                "tcp",
                "-i",
                self.proxy_url,
                "-frames:v",
                "1",
                "-q:v",
                "2",
                p,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                await asyncio.wait_for(proc.wait(), timeout=15)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                logger.warning("ffmpeg killed (timeout)")
                return None, None
            if proc.returncode != 0:
                return None, None
            with open(p, "rb") as f:
                jpeg = f.read()
            img = Image.open(p)
            frame = np.array(img).transpose(2, 0, 1).astype(np.float32) / 255.0
            return jpeg, frame
        except Exception as e:
            logger.warning("Capture failed: %s", e)
            return None, None
        finally:
            try:
                os.unlink(p)
            except OSError:
                pass

    @property
    def idle_cycles(self) -> int:
        return self._consecutive_no_motion
