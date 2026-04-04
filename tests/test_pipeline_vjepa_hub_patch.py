from __future__ import annotations

from pathlib import Path

from pipeline_unified import (
    _load_vjepa2_from_torch_hub,
    _patch_cached_vjepa_hub_base_url,
)


def test_patch_cached_vjepa_hub_base_url_rewrites_localhost_checkpoint_url(
    tmp_path: Path,
) -> None:
    hub_root = tmp_path / "hub"
    backbones = (
        hub_root / "facebookresearch_vjepa2_main" / "src" / "hub" / "backbones.py"
    )
    backbones.parent.mkdir(parents=True)
    backbones.write_text('VJEPA_BASE_URL = "http://localhost:8300"\nOTHER = "keep"\n')

    patched = _patch_cached_vjepa_hub_base_url(hub_root)

    assert patched is True
    assert "https://dl.fbaipublicfiles.com/vjepa2" in backbones.read_text()
    assert "http://localhost:8300" not in backbones.read_text()


def test_patch_cached_vjepa_hub_base_url_is_noop_when_cache_missing(
    tmp_path: Path,
) -> None:
    assert _patch_cached_vjepa_hub_base_url(tmp_path / "hub") is False


def test_load_vjepa2_retries_after_populating_cold_cache(
    monkeypatch, tmp_path: Path
) -> None:
    hub_root = tmp_path / "hub"
    backbones = (
        hub_root / "facebookresearch_vjepa2_main" / "src" / "hub" / "backbones.py"
    )
    calls: list[tuple[str, str]] = []

    class FakeTorchHub:
        def load(self, repo: str, model: str, **kwargs):
            calls.append((repo, kwargs.get("source", "")))
            if kwargs.get("source") == "local":
                if not backbones.exists():
                    raise RuntimeError("cache missing")
                if 'VJEPA_BASE_URL = "http://localhost:8300"' in backbones.read_text():
                    raise RuntimeError("unpatched cache")
                return "encoder", "predictor"

            backbones.parent.mkdir(parents=True, exist_ok=True)
            backbones.write_text('VJEPA_BASE_URL = "http://localhost:8300"\n')
            return "downloaded", "ignored"

    class FakeTorch:
        hub = FakeTorchHub()

    monkeypatch.setattr("pipeline_unified.torch", FakeTorch(), raising=False)

    encoder, predictor = _load_vjepa2_from_torch_hub(hub_root)

    assert (encoder, predictor) == ("encoder", "predictor")
    # First attempt (local) is skipped because backbones doesn't exist
    # Second attempt (remote) is called with VJEPA_REPO
    # Third attempt (local) is called with absolute local_repo_path
    assert calls == [
        ("facebookresearch/vjepa2", ""),
        (str(hub_root / "facebookresearch_vjepa2_main"), "local"),
    ]
    assert "https://dl.fbaipublicfiles.com/vjepa2" in backbones.read_text()
