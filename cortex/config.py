"""Centralised Cortex configuration — single source of truth for all env vars.

Uses pydantic-settings BaseSettings so values can come from env vars, a .env
file, or the defaults below.  Every other module should call ``get_config()``
instead of reading ``os.environ`` directly.

Env var names are **not** prefixed — they keep their original names so that
existing deployments keep working without changes.
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class CortexConfig(BaseSettings):
    """All tuneable knobs for the Cortex service."""

    model_config = SettingsConfigDict(env_prefix="", env_file=".env")

    # ── LLM (IoTeX AI Gateway / any OpenAI-compatible provider) ──────────

    llm_base_url: str = "https://gateway.iotex.ai/v1"
    llm_api_key: str = ""
    llm_model: str = "gemini-2.5-flash"

    # ── VLM (vision-language model) ──────────────────────────────────────

    trio_inference_url: str = ""
    vlm_api_base: str = ""
    vlm_api_key: str = "not-needed"
    vlm_model: str = "mlx-community/Qwen3-VL-8B-Instruct-4bit"

    # ── Notifications (Resend email) ─────────────────────────────────────

    resend_api_key: str = ""
    resend_from: str = "Trio Alerts <notifications@trio.dev>"

    # ── Database ──────────────────────────────────────────────────────────

    database_url: str = ""

    # ── Inference ─────────────────────────────────────────────────────────

    trio_yolo_model: str = ""

    # ── Derived helpers ───────────────────────────────────────────────────

    @model_validator(mode="after")
    def _apply_fallbacks(self) -> CortexConfig:
        # LLM_API_KEY falls back to GEMINI_API_KEY for backward compat
        if not self.llm_api_key:
            self.llm_api_key = os.environ.get("GEMINI_API_KEY", "")
        # VLM_API_BASE falls back to localhost default
        if not self.vlm_api_base:
            self.vlm_api_base = "http://localhost:8899/v1"
        # YOLO model path falls back to project-root default
        if not self.trio_yolo_model:
            self.trio_yolo_model = str(_PROJECT_ROOT / "models" / "yolov10n.pt")
        return self


# ── Singleton ──────────────────────────────────────────────────────────────

_config: CortexConfig | None = None


def get_config() -> CortexConfig:
    """Return the (cached) global CortexConfig instance."""
    global _config
    if _config is None:
        _config = CortexConfig()  # type: ignore[assignment]
    return _config
