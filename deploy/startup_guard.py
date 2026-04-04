from __future__ import annotations

import argparse
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


def _process_is_running(pid: int) -> bool:
    if pid <= 0:
        return False

    try:
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "stat="],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return False

    if result.returncode != 0:
        return False

    status = result.stdout.strip()
    return bool(status) and "Z" not in status


def _fetch_health(url: str, timeout_seconds: float) -> str:
    with urllib.request.urlopen(url, timeout=timeout_seconds) as response:
        return response.read().decode("utf-8")


def _emit_log_tail(log_file: Path, tail_lines: int) -> None:
    if not log_file.exists():
        return

    lines = log_file.read_text().splitlines()
    print(f"Last {min(len(lines), tail_lines)} line(s) from {log_file}:")
    for line in lines[-tail_lines:]:
        print(line)


def guard_service(
    pid: int,
    url: str,
    service_name: str,
    log_file: Path,
    timeout_seconds: float,
    poll_interval_seconds: float = 1.0,
    request_timeout_seconds: float = 1.0,
    tail_lines: int = 20,
) -> int:
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None

    while time.monotonic() < deadline:
        if not _process_is_running(pid):
            print(f"{service_name} exited before it became healthy (PID {pid}).")
            _emit_log_tail(log_file, tail_lines)
            return 1

        try:
            print(_fetch_health(url, request_timeout_seconds))
            return 0
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc

        time.sleep(poll_interval_seconds)

    print(f"{service_name} did not become healthy within {timeout_seconds}s.")
    if last_error is not None:
        print(f"Last health check error: {last_error}")
    _emit_log_tail(log_file, tail_lines)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Wait for a background service to stay up and become healthy."
    )
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--service-name", default="Service")
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=float(os.environ.get("HEALTH_TIMEOUT_SECONDS", "15")),
    )
    parser.add_argument(
        "--poll-interval-seconds",
        type=float,
        default=float(os.environ.get("HEALTH_POLL_SECONDS", "1")),
    )
    parser.add_argument(
        "--request-timeout-seconds",
        type=float,
        default=float(os.environ.get("HEALTH_REQUEST_TIMEOUT_SECONDS", "1")),
    )
    parser.add_argument("--tail-lines", type=int, default=20)
    args = parser.parse_args(argv)

    return guard_service(
        pid=args.pid,
        url=args.url,
        service_name=args.service_name,
        log_file=args.log_file,
        timeout_seconds=args.timeout_seconds,
        poll_interval_seconds=args.poll_interval_seconds,
        request_timeout_seconds=args.request_timeout_seconds,
        tail_lines=args.tail_lines,
    )


if __name__ == "__main__":
    raise SystemExit(main())
