from __future__ import annotations

import importlib
import sys


def test_vlm_client_defaults_to_openai_when_no_env_vars(monkeypatch) -> None:
    module_name = "cortex.vlm_client"
    config_name = "cortex.config"
    sys.modules.pop(module_name, None)
    sys.modules.pop(config_name, None)

    monkeypatch.delenv("TRIO_INFERENCE_URL", raising=False)
    monkeypatch.delenv("VLM_API_BASE", raising=False)

    vlm_client = importlib.import_module(module_name)
    from cortex.config import get_config

    cfg = get_config()
    assert cfg.trio_inference_url == ""
    assert vlm_client._use_trio_core() is False
    assert cfg.vlm_api_base == "http://localhost:8899/v1"


def test_create_app_has_no_inference_routes() -> None:
    from api import server

    app = server.create_app()

    route_paths = {route.path for route in app.routes}
    assert "/api/inference/status" not in route_paths
