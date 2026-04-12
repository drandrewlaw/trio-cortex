from __future__ import annotations

import importlib
import sys

import httpx


def test_describe_frame_calls_trio_core_and_returns_result(monkeypatch) -> None:
    module_name = "cortex.vlm_client"
    config_name = "cortex.config"
    sys.modules.pop(module_name, None)
    sys.modules.pop(config_name, None)

    monkeypatch.setenv("TRIO_INFERENCE_URL", "http://localhost:11565")

    vlm_client = importlib.import_module(module_name)

    calls: list[str] = []

    def fake_post(url: str, **kwargs):
        calls.append(url)
        request = httpx.Request("POST", url)
        if url.endswith("/api/inference/describe"):
            return httpx.Response(
                200,
                request=request,
                json={
                    "text": "a busy street scene",
                    "model": "trio-core",
                    "usage": {"total_tokens": 42},
                },
            )
        raise AssertionError(f"unexpected url {url}")

    monkeypatch.setattr(vlm_client.httpx, "post", fake_post)

    result = vlm_client.describe_frame("abcd", "describe this")

    assert result["text"] == "a busy street scene"
    assert result["model"] == "trio-core"
    assert calls == [
        "http://localhost:11565/api/inference/describe",
    ]


def test_describe_frame_returns_error_dict_on_trio_core_failure(monkeypatch) -> None:
    module_name = "cortex.vlm_client"
    config_name = "cortex.config"
    sys.modules.pop(module_name, None)
    sys.modules.pop(config_name, None)

    monkeypatch.setenv("TRIO_INFERENCE_URL", "http://localhost:11565")

    vlm_client = importlib.import_module(module_name)

    def fake_post(url: str, **kwargs):
        request = httpx.Request("POST", url)
        response = httpx.Response(500, request=request)
        raise httpx.HTTPStatusError("server error", request=request, response=response)

    monkeypatch.setattr(vlm_client.httpx, "post", fake_post)

    result = vlm_client.describe_frame("abcd", "describe this")

    assert "error" in result
    assert result["text"] == "ERROR: VLM inference failed"
