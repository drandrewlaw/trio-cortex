from __future__ import annotations

import importlib
import sys


def test_vlm_client_defaults_to_trio_inference_url(monkeypatch) -> None:
    module_name = "cortex.vlm_client"
    config_name = "cortex.config"
    sys.modules.pop(module_name, None)
    sys.modules.pop(config_name, None)

    monkeypatch.delenv("TRIO_INFERENCE_URL", raising=False)

    importlib.import_module(module_name)
    from cortex.config import get_config

    cfg = get_config()
    assert cfg.trio_inference_url.startswith("http://localhost:")

    vlm_client = importlib.import_module(module_name)
    assert callable(vlm_client.describe_frame)


def test_create_app_has_no_inference_routes() -> None:
    from api import server

    app = server.create_app()

    route_paths = {route.path for route in app.routes}
    assert "/api/inference/status" not in route_paths
