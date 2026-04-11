from __future__ import annotations

import importlib
import sys

import httpx


def test_describe_frame_falls_back_to_openai_on_trio_core_404(monkeypatch) -> None:
    module_name = "cortex.vlm_client"
    config_name = "cortex.config"
    sys.modules.pop(module_name, None)
    sys.modules.pop(config_name, None)

    monkeypatch.setenv("TRIO_INFERENCE_URL", "http://localhost:11565")
    monkeypatch.setenv("VLM_API_BASE", "http://localhost:11565/v1")

    vlm_client = importlib.import_module(module_name)

    calls: list[str] = []

    def fake_post(url: str, **kwargs):
        calls.append(url)
        request = httpx.Request("POST", url)
        if url.endswith("/api/inference/describe"):
            response = httpx.Response(404, request=request)
            raise httpx.HTTPStatusError("missing", request=request, response=response)
        if url.endswith("/chat/completions"):
            return httpx.Response(
                200,
                request=request,
                json={
                    "choices": [
                        {"message": {"content": "scene ok"}},
                    ],
                    "usage": {"total_tokens": 5},
                },
            )
        raise AssertionError(f"unexpected url {url}")

    monkeypatch.setattr(vlm_client.httpx, "post", fake_post)

    result = vlm_client.describe_frame("abcd", "describe this")

    assert result["text"] == "scene ok"
    assert calls == [
        "http://localhost:11565/api/inference/describe",
        "http://localhost:11565/v1/chat/completions",
    ]
