from __future__ import annotations

import importlib
import sys


def test_vlm_client_defaults_to_openai_when_no_env_vars(monkeypatch) -> None:
    module_name = "cortex.vlm_client"
    sys.modules.pop(module_name, None)

    monkeypatch.delenv("TRIO_INFERENCE_URL", raising=False)
    monkeypatch.delenv("VLM_API_BASE", raising=False)

    vlm_client = importlib.import_module(module_name)

    assert vlm_client.TRIO_INFERENCE_URL == ""
    assert vlm_client._use_trio_core() is False
    assert vlm_client.VLM_API_BASE == "http://localhost:8899/v1"


def test_create_app_has_no_inference_routes() -> None:
    from api import server

    app = server.create_app()

    route_paths = {route.path for route in app.routes}
    assert "/api/inference/status" not in route_paths
