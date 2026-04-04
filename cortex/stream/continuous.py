"""Continuous RTSP stream processor — background subtraction + YOLO trigger.

SOTA approach: continuously watch the video stream, detect foreground objects
with OpenCV MOG2 (~1ms/frame), only trigger YOLO when motion is real.

Architecture:
  RTSP stream (10fps, 640x360 for detection; high-res grab for LPR/face)
    → MOG2 background subtraction (1ms/frame, learns sun/shadow/leaves)
    → Foreground detected? → YOLO confirmation (50ms)
    → YOLO count changed? → Grab high-res frame → VLM (33s)

This catches a person walking through in 5 seconds, vs polling which misses 83%.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from dataclasses import dataclass
from threading import Thread, Event

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore  # Optional: only needed when ContinuousStreamProcessor is used
import numpy as np

logger = logging.getLogger("trio.stream")


@dataclass
class StreamEvent:
    """An event detected from the continuous stream."""

    event_type: str  # motion_start, motion_end, object_change
    frame: np.ndarray  # BGR frame
    frame_chw: np.ndarray  # CHW float32 for VLM
    jpeg: bytes  # JPEG encoded
    yolo_people: int
    yolo_vehicles: int
    timestamp: float
    prev_counts: tuple[int, int] = (
        -1,
        -1,
    )  # previous (people, vehicles) for temporal context
    temporal_context: str = ""  # e.g. "people went from 3 to 5"


class ContinuousStreamProcessor:
    """Watch RTSP stream continuously, fire events only on real activity."""

    def __init__(
        self,
        rtsp_url: str,
        fps: int = 5,
        min_contour_area: int = 3000,
        motion_frames_required: int = 3,
        url_refresher: callable = None,
        ffmpeg_headers: str = None,
    ):
        self.rtsp_url = rtsp_url
        self._url_refresher = (
            url_refresher  # callable that returns fresh URL (for HLS token refresh)
        )
        self._ffmpeg_headers = (
            ffmpeg_headers  # extra headers for HLS (User-Agent, Referer)
        )
        self.target_fps = fps
        self.min_contour_area = min_contour_area
        self.motion_frames_required = motion_frames_required

        # Background subtractor — learns sun/shadow patterns over time
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=1000,  # longer history = slower adaptation (doesn't absorb cars/people)
            varThreshold=16,  # more sensitive (default=16, was 25)
            detectShadows=True,  # separate shadows from real objects
        )
        # Low learning rate: background model updates slowly
        # This prevents a parked car from being absorbed into "background" too quickly
        self._learning_rate = 0.002  # default is ~0.01, we use 5x slower

        # State
        self._running = False
        self._stop_event = Event()
        self._event_queue: asyncio.Queue | None = None
        self._thread: Thread | None = None
        self._last_frame: np.ndarray | None = (
            None  # Latest frame for V-JEPA periodic checks
        )
        self._motion_count = 0
        self._last_yolo_counts = (-1, -1)
        self._yolo_history: list[tuple[int, int]] = []
        self._frames_since_activity = 0
        self._last_event_time = 0.0  # cooldown: min 30s between events
        self._event_cooldown = 30.0
        self._last_hash = None  # perceptual hash for frame dedup
        from collections import deque

        self._recent_frames: deque[np.ndarray] = deque(maxlen=5)  # temporal buffer

        # Stats
        self.stats = {
            "frames_processed": 0,
            "motion_detected": 0,
            "yolo_triggered": 0,
            "events_fired": 0,
            "bg_updates": 0,
        }

    async def start(self, event_queue: asyncio.Queue):
        """Start continuous stream processing in a background thread."""
        self._event_queue = event_queue
        self._stop_event.clear()
        self._running = True
        self._thread = Thread(target=self._stream_loop, daemon=True)
        self._thread.start()
        logger.info(
            "Stream processor started (target %d fps, min_area=%d)",
            self.target_fps,
            self.min_contour_area,
        )

    def stop(self):
        """Stop the stream processor."""
        self._stop_event.set()
        self._running = False
        if self._thread:
            self._thread.join(timeout=10)
        logger.info("Stream processor stopped")

    def _stream_loop(self):
        """Main stream loop — persistent ffmpeg connection, true continuous stream.

        Single ffmpeg process maintains RTSP connection and outputs raw frames.
        No per-frame overhead. True real-time processing.

        Includes heartbeat: if no frames received for 30s, kill and reconnect ffmpeg.
        """
        import select
        import subprocess

        W, H = 640, 360
        frame_size = W * H * 3
        fps = self.target_fps
        READ_TIMEOUT = 30  # seconds — if no data for 30s, reconnect

        while not self._stop_event.is_set():
            # Refresh URL if refresher provided (HLS token expiry)
            stream_url = self.rtsp_url
            if self._url_refresher:
                try:
                    fresh = self._url_refresher()
                    if fresh:
                        stream_url = fresh
                except Exception as e:
                    logger.warning("URL refresh failed: %s, using last URL", e)

            # Build ffmpeg command — auto-detect RTSP vs HLS
            is_rtsp = stream_url.startswith("rtsp://")
            cmd = ["ffmpeg"]
            if is_rtsp:
                cmd += ["-rtsp_transport", "tcp"]
            if self._ffmpeg_headers:
                cmd += ["-headers", self._ffmpeg_headers]
            cmd += [
                "-i",
                stream_url,
                "-vf",
                f"scale={W}:{H},fps={fps}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-",
            ]

            logger.info(
                "Starting persistent ffmpeg connection (fps=%d, %s)...",
                fps,
                "RTSP" if is_rtsp else "HLS",
            )
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=frame_size * 2,
            )

            try:
                last_frame_time = time.monotonic()
                while not self._stop_event.is_set():
                    # Non-blocking read with timeout — detect stalled ffmpeg
                    ready, _, _ = select.select([proc.stdout], [], [], READ_TIMEOUT)
                    if not ready:
                        logger.warning(
                            "Stream stalled (no data for %ds), reconnecting...",
                            READ_TIMEOUT,
                        )
                        break

                    raw = proc.stdout.read(frame_size)
                    last_frame_time = time.monotonic()
                    if len(raw) < frame_size:
                        logger.warning(
                            "Stream broken (got %d/%d bytes)", len(raw), frame_size
                        )
                        break

                    frame = np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 3)
                    self._last_frame = frame.copy()  # Store for V-JEPA periodic checks
                    self.stats["frames_processed"] += 1

                    # ── Gap 1: Dual motion filter (MOG2 + perceptual hash) ──

                    # Filter A: Perceptual hash — fast reject identical frames (<1ms)
                    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    frame_small = cv2.resize(frame_gray, (16, 16))
                    frame_hash = (frame_small > frame_small.mean()).flatten()
                    if hasattr(self, "_last_hash") and self._last_hash is not None:
                        hamming = np.count_nonzero(frame_hash != self._last_hash)
                        if hamming < 3:  # nearly identical frame, skip entirely
                            self._frames_since_activity += 1
                            self._last_hash = frame_hash
                            continue
                    self._last_hash = frame_hash

                    # Filter B: MOG2 background subtraction (~1ms)
                    fg_mask = self.bg_subtractor.apply(
                        frame, learningRate=self._learning_rate
                    )
                    self.stats["bg_updates"] += 1

                    # Remove shadows (gray=127) and noise
                    _, fg_binary = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                    fg_clean = cv2.morphologyEx(fg_binary, cv2.MORPH_OPEN, kernel)
                    fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, kernel)

                    # Find contours
                    contours, _ = cv2.findContours(
                        fg_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    significant_contours = [
                        c
                        for c in contours
                        if cv2.contourArea(c) > self.min_contour_area
                    ]

                    if significant_contours:
                        self._motion_count += 1
                        self._frames_since_activity = 0
                    else:
                        self._motion_count = max(0, self._motion_count - 1)
                        self._frames_since_activity += 1

                    # ── Gap 3: Buffer recent frames for temporal context ──
                    self._recent_frames.append(frame.copy())  # deque auto-evicts oldest

                    # ── Motion confirmed? Run YOLO ──
                    if self._motion_count >= self.motion_frames_required:
                        self.stats["motion_detected"] += 1
                        self._run_yolo_and_check(frame, time.monotonic())
                        self._motion_count = 0

                    # Log periodically
                    if self.stats["frames_processed"] % max(fps * 30, 30) == 0:
                        logger.info(
                            "Stream: %d frames, %d motion, %d YOLO, %d events | idle %.0fs",
                            self.stats["frames_processed"],
                            self.stats["motion_detected"],
                            self.stats["yolo_triggered"],
                            self.stats["events_fired"],
                            self._frames_since_activity / max(fps, 1),
                        )

            except Exception as e:
                logger.warning("Stream error: %s", e)
            finally:
                # Close pipes BEFORE terminating to prevent fd leak
                try:
                    if proc.stdout:
                        proc.stdout.close()
                except Exception:
                    pass
                try:
                    if proc.stderr:
                        proc.stderr.close()
                except Exception:
                    pass
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
                    proc.wait()  # reap zombie

            if not self._stop_event.is_set():
                logger.info("Reconnecting in 3s...")
                time.sleep(3)

        logger.info("Stream loop ended")

    def _run_yolo_and_check(self, frame: np.ndarray, timestamp: float):
        """Run YOLO on frame, fire event if object counts changed."""
        import sys
        from pathlib import Path

        sys.path.insert(
            0, str(Path(__file__).parent.parent.parent / "trio-core" / "src")
        )

        from cortex.detector import detect

        self.stats["yolo_triggered"] += 1

        yolo = detect(frame)
        people = yolo["people_count"]
        vehicles = yolo["vehicle_count"]
        current = (people, vehicles)

        # Stability check — add to history (5-frame window)
        self._yolo_history.append(current)
        if len(self._yolo_history) > 5:
            self._yolo_history = self._yolo_history[-5:]

        # Need 3 out of 5 frames with same count to be "stable"
        if len(self._yolo_history) >= 3:
            most_common = Counter(self._yolo_history).most_common(1)[0][0]
            count_freq = Counter(self._yolo_history).most_common(1)[0][1]
            if count_freq < 3:
                return  # not yet stable — wait for more frames

            # Cooldown: don't fire events faster than every 30s
            now = time.monotonic()
            if now - self._last_event_time < self._event_cooldown:
                return

            if most_common != self._last_yolo_counts:
                # Object count changed — fire event!
                old_counts = self._last_yolo_counts
                self._last_yolo_counts = most_common
                self._last_event_time = now
                self.stats["events_fired"] += 1

                # Grab high-res frame for VLM (640x360 is too low for good descriptions)
                import subprocess
                import tempfile
                import os

                hires_frame = frame  # fallback to low-res
                hires_jpeg = None
                try:
                    with tempfile.NamedTemporaryFile(
                        suffix=".jpg", delete=False
                    ) as tmp:
                        hires_path = tmp.name
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-y",
                            "-rtsp_transport",
                            "tcp",
                            "-i",
                            self.rtsp_url,
                            "-frames:v",
                            "1",
                            "-q:v",
                            "2",
                            hires_path,
                        ],
                        capture_output=True,
                        timeout=10,
                    )
                    if os.path.exists(hires_path):
                        hires_frame = cv2.imread(hires_path)
                        with open(hires_path, "rb") as f:
                            hires_jpeg = f.read()
                    os.unlink(hires_path)
                except Exception:
                    pass

                if not hires_jpeg:  # None or empty bytes
                    _, jpeg_buf = cv2.imencode(
                        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85]
                    )
                    hires_jpeg = jpeg_buf.tobytes()

                jpeg = hires_jpeg

                # Convert to CHW float32 for VLM
                frame_rgb = cv2.cvtColor(
                    hires_frame if hires_frame is not None else frame, cv2.COLOR_BGR2RGB
                )
                frame_chw = frame_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0

                # Build temporal context string
                old_p, old_v = old_counts if old_counts != (-1, -1) else (0, 0)
                new_p, new_v = most_common
                ctx_parts = []
                if new_p != old_p:
                    ctx_parts.append(f"people changed from {old_p} to {new_p}")
                if new_v != old_v:
                    ctx_parts.append(f"vehicles changed from {old_v} to {new_v}")
                temporal_ctx = "; ".join(ctx_parts) if ctx_parts else "scene changed"

                event = StreamEvent(
                    event_type="object_change",
                    frame=frame,
                    frame_chw=frame_chw,
                    jpeg=jpeg,
                    yolo_people=most_common[0],
                    yolo_vehicles=most_common[1],
                    timestamp=timestamp,
                    prev_counts=old_counts,
                    temporal_context=temporal_ctx,
                )

                # Put event in async queue (thread-safe)
                if self._event_queue:
                    try:
                        self._event_queue.put_nowait(event)
                        logger.info(
                            "EVENT: %d→%d people, %d→%d vehicles",
                            old_counts[0],
                            most_common[0],
                            old_counts[1],
                            most_common[1],
                        )
                    except asyncio.QueueFull:
                        logger.warning("Event queue full, dropping event")
