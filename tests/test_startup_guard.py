from __future__ import annotations

import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from deploy.startup_guard import guard_service


class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path != "/health":
            self.send_response(404)
            self.end_headers()
            return

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        del format, args


@pytest.fixture
def health_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _HealthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_guard_service_returns_zero_when_health_comes_up(
    health_server, tmp_path: Path, capsys
) -> None:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    log_file = tmp_path / "cortex.log"
    log_file.write_text("server booting\n")

    try:
        code = guard_service(
            pid=proc.pid,
            url=f"http://127.0.0.1:{health_server.server_port}/health",
            service_name="Cortex",
            log_file=log_file,
            timeout_seconds=0.5,
            poll_interval_seconds=0.05,
            request_timeout_seconds=0.05,
        )
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    assert code == 0
    assert '{"status":"ok"}' in capsys.readouterr().out


def test_guard_service_returns_nonzero_and_tails_log_when_process_dies(
    tmp_path: Path, capsys
) -> None:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.05)"])
    log_file = tmp_path / "cortex.log"
    log_file.write_text(
        "startup\n"
        "ERROR: [Errno 98] error while attempting to bind on address ('0.0.0.0', 8000): address already in use\n"
    )

    code = guard_service(
        pid=proc.pid,
        url="http://127.0.0.1:9/health",
        service_name="Cortex",
        log_file=log_file,
        timeout_seconds=1.0,
        poll_interval_seconds=0.05,
        request_timeout_seconds=0.05,
    )

    proc.wait(timeout=5)

    output = capsys.readouterr().out
    assert code == 1
    assert "Cortex exited before it became healthy" in output
    assert "address already in use" in output


def test_guard_service_returns_nonzero_when_health_never_comes_up(
    tmp_path: Path, capsys
) -> None:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    log_file = tmp_path / "cortex.log"
    log_file.write_text("still booting\n")

    try:
        code = guard_service(
            pid=proc.pid,
            url="http://127.0.0.1:9/health",
            service_name="Cortex",
            log_file=log_file,
            timeout_seconds=0.2,
            poll_interval_seconds=0.05,
            request_timeout_seconds=0.05,
        )
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    output = capsys.readouterr().out
    assert code == 1
    assert "Cortex did not become healthy within 0.2s" in output
    assert "still booting" in output
