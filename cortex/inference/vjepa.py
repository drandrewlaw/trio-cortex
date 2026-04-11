from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

logger = logging.getLogger("cortex.inference.vjepa")

VJEPA_REPO = "facebookresearch/vjepa2"
VJEPA_MODEL = "vjepa2_1_vit_base_384"
VJEPA_HUB_CACHE_DIRNAME = "facebookresearch_vjepa2_main"
VJEPA_PUBLIC_BASE_URL = "https://dl.fbaipublicfiles.com/vjepa2"


class VjepaRuntime:
    def __init__(self) -> None:
        self._encoder = None
        self._device: str | None = None
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._transform_cache: dict[int, transforms.Compose] = {}
        self._error: str | None = None

    @property
    def loaded(self) -> bool:
        return self._encoder is not None

    @property
    def error(self) -> str | None:
        return self._error

    @property
    def device(self) -> str | None:
        return self._device

    def ensure_loaded(self):
        if self._encoder is not None:
            return self._encoder

        with self._lock:
            if self._encoder is not None:
                return self._encoder
            try:
                from cortex.inference.base import select_device

                self._device = select_device()
                encoder = self._load_encoder()
                self._encoder = encoder.to(self._device).eval()
                self._error = None
                logger.info("V-JEPA 2 encoder loaded (87M params, %s)", self._device)
                return self._encoder
            except Exception as exc:
                self._error = str(exc)
                raise RuntimeError(f"V-JEPA unavailable: {exc}") from exc

    def encode_scene(
        self,
        frames_bgr: Sequence[np.ndarray],
        *,
        resolution: int,
    ) -> np.ndarray:
        encoder = self.ensure_loaded()
        transform = self._get_transform(resolution)

        t0 = time.time()
        tensors = []
        for frame_bgr in frames_bgr:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            tensors.append(transform(Image.fromarray(rgb)))
        preprocess_ms = (time.time() - t0) * 1000

        t1 = time.time()
        video = torch.stack(tensors, dim=1).unsqueeze(0).to(self._device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        transfer_ms = (time.time() - t1) * 1000

        t2 = time.time()
        with self._infer_lock, torch.no_grad():
            feat = encoder(video)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        gpu_ms = (time.time() - t2) * 1000

        result = feat.mean(dim=1).squeeze(0).cpu().numpy()
        total_ms = (time.time() - t0) * 1000
        logger.debug(
            "V-JEPA encode: preprocess=%.0fms transfer=%.0fms gpu=%.0fms "
            "total=%.0fms frames=%d",
            preprocess_ms,
            transfer_ms,
            gpu_ms,
            total_ms,
            len(frames_bgr),
        )
        return result

    def _get_transform(self, resolution: int) -> transforms.Compose:
        transform = self._transform_cache.get(resolution)
        if transform is None:
            transform = transforms.Compose(
                [
                    transforms.Resize((resolution, resolution)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )
            self._transform_cache[resolution] = transform
        return transform

    def _load_encoder(self):
        hub_root = Path(torch.hub.get_dir())
        local_repo_path = str(hub_root / VJEPA_HUB_CACHE_DIRNAME)
        backbones_path = (
            hub_root / VJEPA_HUB_CACHE_DIRNAME / "src" / "hub" / "backbones.py"
        )

        self._patch_hub_base_url(hub_root)

        if backbones_path.exists():
            try:
                encoder, _predictor = torch.hub.load(
                    local_repo_path, VJEPA_MODEL, source="local"
                )
                return encoder
            except Exception:
                torch.hub.load(VJEPA_REPO, VJEPA_MODEL, force_reload=False)
                self._patch_hub_base_url(hub_root)
                encoder, _predictor = torch.hub.load(
                    local_repo_path, VJEPA_MODEL, source="local"
                )
                return encoder

        torch.hub.load(VJEPA_REPO, VJEPA_MODEL, force_reload=False)
        self._patch_hub_base_url(hub_root)
        encoder, _predictor = torch.hub.load(
            local_repo_path, VJEPA_MODEL, source="local"
        )
        return encoder

    def _patch_hub_base_url(self, hub_root: Path) -> bool:
        backbones_path = (
            hub_root / VJEPA_HUB_CACHE_DIRNAME / "src" / "hub" / "backbones.py"
        )
        if not backbones_path.exists():
            return False
        text = backbones_path.read_text()
        broken = 'VJEPA_BASE_URL = "http://localhost:8300"'
        fixed = f'VJEPA_BASE_URL = "{VJEPA_PUBLIC_BASE_URL}"'
        if broken not in text:
            return False
        backbones_path.write_text(text.replace(broken, fixed))
        return True
