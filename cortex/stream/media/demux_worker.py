from __future__ import annotations

import logging
import os
import subprocess
import threading
from collections.abc import Callable

logger = logging.getLogger(__name__)

DEFAULT_RTSP_TRANSPORT = "tcp"
DEFAULT_HTTP_PROBE_SIZE_BYTES = 32 * 1024
DEFAULT_HTTP_ANALYZE_DURATION_US = 500_000


def build_rtsp_demux_cmd(
    stream_url: str,
    *,
    rtsp_transport: str = DEFAULT_RTSP_TRANSPORT,
) -> list[str]:
    """Build ffmpeg command for RTSP demuxing into MPEG-TS stdout."""
    return [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-rtsp_transport",
        rtsp_transport,
        "-i",
        stream_url,
        "-c:v",
        "copy",
        "-an",
        "-f",
        "mpegts",
        "pipe:1",
    ]


def build_http_demux_cmd(
    stream_url: str,
    proxy_url: str | None = None,
    *,
    headers: str | None = None,
    low_latency: bool = False,
    probe_size_bytes: int = DEFAULT_HTTP_PROBE_SIZE_BYTES,
    analyze_duration_us: int = DEFAULT_HTTP_ANALYZE_DURATION_US,
) -> list[str]:
    """Build ffmpeg command for HTTP/HTTPS demuxing into MPEG-TS stdout."""
    proxy_args: list[str] = ["-http_proxy", proxy_url] if proxy_url else []
    header_args: list[str] = ["-headers", headers] if headers else []
    base_low_latency_args = ["-fflags", "nobuffer", "-flags", "low_delay"]
    extra_low_latency_args: list[str] = []
    if low_latency:
        extra_low_latency_args = [
            "-probesize",
            str(probe_size_bytes),
            "-analyzeduration",
            str(analyze_duration_us),
        ]

    return [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        *proxy_args,
        *header_args,
        *base_low_latency_args,
        *extra_low_latency_args,
        "-i",
        stream_url,
        "-c:v",
        "copy",
        "-an",
        "-f",
        "mpegts",
        "pipe:1",
    ]


class FfmpegDemuxWorker:
    """Long-lived ffmpeg subprocess that emits compressed MPEG-TS bytes."""

    def __init__(
        self,
        stream_url: str,
        *,
        cmd_builder: Callable[[str], list[str]] | None = None,
        subprocess_env: dict[str, str] | None = None,
        chunk_size: int = 64 * 1024,
    ) -> None:
        self.stream_url = stream_url
        self._cmd_builder = cmd_builder or build_rtsp_demux_cmd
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

    def read_chunk(self) -> bytes:
        if self.process is None or self.process.stdout is None:
            return b""
        return self.process.stdout.read(self._chunk_size)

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
