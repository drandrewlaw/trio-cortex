from __future__ import annotations

import logging
import os
import select
import subprocess
import threading
from collections.abc import Callable

logger = logging.getLogger(__name__)

DEFAULT_RTSP_TRANSPORT = "tcp"
DEFAULT_HTTP_PROBE_SIZE_BYTES = 256 * 1024
DEFAULT_HTTP_ANALYZE_DURATION_US = 1_000_000
DEFAULT_ANALYSIS_VIDEO_CODEC = "libx264"


def build_analysis_filter(width: int, height: int, fps: float) -> str:
    fps_str = f"{fps:g}"
    return (
        f"fps={fps_str},"
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black"
    )


def build_analysis_output_args(width: int, height: int, fps: float) -> list[str]:
    return [
        "-map",
        "0:v:0",
        "-vf",
        build_analysis_filter(width, height, fps),
        "-an",
        "-sn",
        "-dn",
        "-c:v",
        DEFAULT_ANALYSIS_VIDEO_CODEC,
        "-preset",
        "veryfast",
        "-tune",
        "zerolatency",
        "-g",
        str(max(1, round(fps))),
        "-bf",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-flush_packets",
        "1",
        "-f",
        "mpegts",
        "pipe:1",
    ]


def build_rtsp_demux_cmd(
    stream_url: str,
    *,
    analysis_width: int,
    analysis_height: int,
    analysis_fps: float,
    rtsp_transport: str = DEFAULT_RTSP_TRANSPORT,
) -> list[str]:
    """Build ffmpeg command for RTSP demuxing into MPEG-TS stdout."""
    output_args = build_analysis_output_args(
        analysis_width, analysis_height, analysis_fps
    )
    return [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-rtsp_transport",
        rtsp_transport,
        "-i",
        stream_url,
        *output_args,
    ]


def build_http_demux_cmd(
    stream_url: str,
    *,
    analysis_width: int,
    analysis_height: int,
    analysis_fps: float,
    proxy_url: str | None = None,
    headers: str | None = None,
    low_latency: bool = False,
    probe_size_bytes: int = DEFAULT_HTTP_PROBE_SIZE_BYTES,
    analyze_duration_us: int = DEFAULT_HTTP_ANALYZE_DURATION_US,
) -> list[str]:
    """Build ffmpeg command for HTTP/HTTPS demuxing into MPEG-TS stdout."""
    input_args: list[str] = []
    if proxy_url:
        input_args += ["-http_proxy", proxy_url]
    if headers:
        input_args += ["-headers", headers]
    if low_latency:
        input_args += [
            "-fflags",
            "nobuffer",
            "-probesize",
            str(probe_size_bytes),
            "-analyzeduration",
            str(analyze_duration_us),
        ]

    output_args = build_analysis_output_args(
        analysis_width, analysis_height, analysis_fps
    )

    return [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        *input_args,
        "-i",
        stream_url,
        *output_args,
    ]


class FfmpegDemuxWorker:
    """Long-lived ffmpeg subprocess that emits compressed MPEG-TS bytes."""

    def __init__(
        self,
        stream_url: str,
        *,
        cmd_builder: Callable[[str], list[str]],
        subprocess_env: dict[str, str] | None = None,
        chunk_size: int = 64 * 1024,
    ) -> None:
        self.stream_url = stream_url
        self._cmd_builder = cmd_builder
        self._subprocess_env = subprocess_env
        self._chunk_size = chunk_size
        self.process: subprocess.Popen[bytes] | None = None
        self._stderr_stop_event = threading.Event()
        self._stderr_thread: threading.Thread | None = None

    def _build_subprocess_env(self) -> dict[str, str] | None:
        if self._subprocess_env is None:
            return None
        env = os.environ.copy()
        env.update(self._subprocess_env)
        return env

    def start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return

        self._stop_stderr_drain()
        self.process = subprocess.Popen(
            self._cmd_builder(self.stream_url),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=self._build_subprocess_env(),
        )
        self._start_stderr_drain()
        logger.info("[DemuxWorker] Started ffmpeg demux for %s", self.stream_url)

    def read_chunk(self, timeout_seconds: float | None = None) -> bytes:
        if self.process is None or self.process.stdout is None:
            return b""
        stdout = self.process.stdout
        if timeout_seconds is not None:
            ready, _, _ = select.select([stdout], [], [], timeout_seconds)
            if not ready:
                return b""
            return os.read(stdout.fileno(), self._chunk_size)
        return stdout.read(self._chunk_size)

    def stop(self) -> None:
        proc = self.process
        if proc is None:
            self._stop_stderr_drain()
            return

        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    logger.warning(
                        "[DemuxWorker] ffmpeg process %d did not die after SIGKILL",
                        proc.pid,
                    )

        self._stop_stderr_drain()
        self.process = None
        logger.info("[DemuxWorker] Stopped ffmpeg demux for %s", self.stream_url)

    def _start_stderr_drain(self) -> None:
        proc = self.process
        if proc is None or proc.stderr is None:
            return

        self._stderr_stop_event.clear()
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            args=(proc,),
            name=f"DemuxWorkerStderr-{id(self)}",
            daemon=True,
        )
        self._stderr_thread.start()

    def _stop_stderr_drain(self) -> None:
        self._stderr_stop_event.set()
        thread = self._stderr_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        self._stderr_thread = None

    def _drain_stderr(self, proc: subprocess.Popen[bytes]) -> None:
        stderr = proc.stderr
        if stderr is None:
            return

        while not self._stderr_stop_event.is_set():
            line = stderr.readline()
            if not line:
                break
            message = line.decode(errors="replace").strip()
            if message:
                logger.info("[DemuxWorker][ffmpeg] %s", message)
