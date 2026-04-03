from __future__ import annotations

import importlib
import sys


def test_vlm_client_does_not_auto_select_trio_inference_when_trio_core_missing(monkeypatch) -> None:
    module_name = "cortex.vlm_client"
    sys.modules.pop(module_name, None)

    monkeypatch.delenv("TRIO_INFERENCE_URL", raising=False)
    monkeypatch.delenv("VLM_API_BASE", raising=False)
    monkeypatch.delenv("TRIO_HOST", raising=False)
    monkeypatch.delenv("TRIO_PORT", raising=False)

    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, package: str | None = None):
        if name == "trio_core":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    vlm_client = importlib.import_module(module_name)

    assert vlm_client.TRIO_INFERENCE_URL == ""
    assert vlm_client._use_trio_core() is False
    assert vlm_client.VLM_API_BASE == "http://localhost:8899/v1"


def test_create_app_skips_inference_routes_when_trio_core_missing(monkeypatch) -> None:
    from api import server

    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, package: str | None = None):
        if name == "trio_core":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    app = server.create_app()

    route_paths = {route.path for route in app.routes}
    assert "/api/inference/status" not in route_paths
