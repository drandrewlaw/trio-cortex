"""Utility helpers for Agent Memory System."""

from __future__ import annotations

import json
from pathlib import Path


def _load_json(path: Path, default):
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return default
