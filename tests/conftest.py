from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def pytest_addoption(parser):
    parser.addoption(
        "--server",
        default="http://localhost:8000",
        help="Cortex server URL for E2E tests",
    )
    parser.addoption(
        "--no-start-server",
        action="store_true",
        default=False,
        help="Skip in-process server startup; test against --server instead",
    )
    parser.addoption(
        "--e2e-duration",
        type=int,
        default=15,
        help="Streaming duration for WHIP E2E test",
    )
    parser.addoption(
        "--e2e-video", default=None, help="Video file path for WHIP E2E test"
    )
