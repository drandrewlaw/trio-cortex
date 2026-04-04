"""Shared LLM client — OpenAI-compatible API (IoTeX AI Gateway / any provider).

Usage:
    from cortex.llm import llm_complete, llm_complete_vision

    text = llm_complete("Summarize this report...", temperature=0.3)
    text = llm_complete("Describe the scene", system="You are a security analyst")
    text = llm_complete_vision("Count people", jpeg_bytes, temperature=0.1)
"""

from __future__ import annotations

import base64
import logging
import os

import httpx

logger = logging.getLogger("trio.llm")

# ---------------------------------------------------------------------------
# Configuration (env vars)
# ---------------------------------------------------------------------------

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://gateway.iotex.ai/v1")
LLM_API_KEY = os.environ.get("LLM_API_KEY") or os.environ.get("GEMINI_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "gemini-2.5-flash")

_timeout = httpx.Timeout(60.0, connect=10.0)


def _get_key() -> str:
    key = os.environ.get("LLM_API_KEY") or os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise ValueError("LLM_API_KEY (or GEMINI_API_KEY) not set")
    return key


def _get_model() -> str:
    return os.environ.get("LLM_MODEL", LLM_MODEL)


def _get_base_url() -> str:
    return os.environ.get("LLM_BASE_URL", LLM_BASE_URL)


# ---------------------------------------------------------------------------
# Sync text completion
# ---------------------------------------------------------------------------


def llm_complete(
    prompt: str,
    *,
    system: str | None = None,
    temperature: float = 0.3,
    max_tokens: int = 1024,
    model: str | None = None,
) -> str:
    """Send a text prompt to the LLM and return the response text.

    Raises ValueError if no API key is set.
    """
    api_key = _get_key()
    base_url = _get_base_url()
    model = model or _get_model()

    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    resp = httpx.post(
        f"{base_url}/chat/completions",
        json=payload,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=_timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"] or ""


# ---------------------------------------------------------------------------
# Async text completion
# ---------------------------------------------------------------------------


async def allm_complete(
    prompt: str,
    *,
    system: str | None = None,
    temperature: float = 0.3,
    max_tokens: int = 1024,
    model: str | None = None,
) -> str:
    """Async version of llm_complete."""
    api_key = _get_key()
    base_url = _get_base_url()
    model = model or _get_model()

    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    async with httpx.AsyncClient(timeout=_timeout) as client:
        resp = await client.post(
            f"{base_url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {api_key}"},
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"] or ""


# ---------------------------------------------------------------------------
# Vision completion (image + text)
# ---------------------------------------------------------------------------


def llm_complete_vision(
    prompt: str,
    image_bytes: bytes,
    *,
    mime_type: str = "image/jpeg",
    temperature: float = 0.2,
    max_tokens: int = 512,
    model: str | None = None,
) -> str:
    """Send an image + text prompt to the LLM (vision mode)."""
    api_key = _get_key()
    base_url = _get_base_url()
    model = model or _get_model()

    b64 = base64.b64encode(image_bytes).decode()

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime_type};base64,{b64}",
                    },
                },
            ],
        }
    ]

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    resp = httpx.post(
        f"{base_url}/chat/completions",
        json=payload,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=_timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"] or ""


async def allm_complete_vision(
    prompt: str,
    image_bytes: bytes,
    *,
    mime_type: str = "image/jpeg",
    temperature: float = 0.2,
    max_tokens: int = 512,
    model: str | None = None,
) -> str:
    """Async version of llm_complete_vision."""
    api_key = _get_key()
    base_url = _get_base_url()
    model = model or _get_model()

    b64 = base64.b64encode(image_bytes).decode()

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime_type};base64,{b64}",
                    },
                },
            ],
        }
    ]

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    async with httpx.AsyncClient(timeout=_timeout) as client:
        resp = await client.post(
            f"{base_url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {api_key}"},
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"] or ""
