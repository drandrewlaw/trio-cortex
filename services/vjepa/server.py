"""V-JEPA Encoding Service — stateless GPU service for scene vector encoding.

Loads the V-JEPA 2 ViT-Base encoder once in VRAM (~400MB) and serves
encoding requests from all pipelines via HTTP.

Usage:
    python -m services.vjepa.server
    # or
    uvicorn services.vjepa.server:app --host 0.0.0.0 --port 11566
"""

from __future__ import annotations

import base64
import io
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field

logger = logging.getLogger("trio.vjepa")

# ---------------------------------------------------------------------------
# Model config
# ---------------------------------------------------------------------------

VJEPA_REPO = "facebookresearch/vjepa2"
VJEPA_MODEL = "vjepa2_1_vit_base_384"
VJEPA_HUB_CACHE_DIRNAME = "facebookresearch_vjepa2_main"
VJEPA_PUBLIC_BASE_URL = "https://dl.fbaipublicfiles.com/vjepa2"

# Global state
_encoder = None
_device = None


def _patch_cached_vjepa_hub_base_url(hub_root: Path) -> bool:
    """Rewrite broken localhost checkpoint URLs in the cached torch-hub V-JEPA source."""
    backbones_path = hub_root / VJEPA_HUB_CACHE_DIRNAME / "src" / "hub" / "backbones.py"
    if not backbones_path.exists():
        return False
    text = backbones_path.read_text()
    broken = 'VJEPA_BASE_URL = "http://localhost:8300"'
    fixed = f'VJEPA_BASE_URL = "{VJEPA_PUBLIC_BASE_URL}"'
    if broken not in text:
        return False
    backbones_path.write_text(text.replace(broken, fixed))
    return True


def _load_encoder():
    """Load V-JEPA 2 encoder to GPU."""
    global _encoder, _device

    if torch.cuda.is_available():
        _device = "cuda"
    elif torch.backends.mps.is_available():
        _device = "mps"
    else:
        _device = "cpu"

    hub_root = Path(torch.hub.get_dir())
    local_repo_path = str(hub_root / VJEPA_HUB_CACHE_DIRNAME)
    backbones_path = hub_root / VJEPA_HUB_CACHE_DIRNAME / "src" / "hub" / "backbones.py"

    _patch_cached_vjepa_hub_base_url(hub_root)

    if backbones_path.exists():
        try:
            encoder, _predictor = torch.hub.load(
                local_repo_path, VJEPA_MODEL, source="local"
            )
        except Exception:
            torch.hub.load(VJEPA_REPO, VJEPA_MODEL, force_reload=False)
            _patch_cached_vjepa_hub_base_url(hub_root)
            encoder, _predictor = torch.hub.load(
                local_repo_path, VJEPA_MODEL, source="local"
            )
    else:
        torch.hub.load(VJEPA_REPO, VJEPA_MODEL, force_reload=False)
        _patch_cached_vjepa_hub_base_url(hub_root)
        encoder, _predictor = torch.hub.load(
            local_repo_path, VJEPA_MODEL, source="local"
        )

    _encoder = encoder.to(_device).eval()
    logger.info("V-JEPA 2 encoder loaded (87M params, %s)", _device)


def _get_transform(resolution: int):
    """Build preprocessing transform for given resolution."""
    return transforms.Compose(
        [
            transforms.Resize((resolution, resolution)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


# ---------------------------------------------------------------------------
# API models
# ---------------------------------------------------------------------------


class EncodeRequest(BaseModel):
    frames_b64: list[str] = Field(..., description="16 base64-encoded JPEG frames")
    resolution: int = Field(384, description="Input resolution (384 or 512)")


class EncodeResponse(BaseModel):
    vector: list[float] = Field(..., description="768-dim scene vector")
    latency_ms: float = Field(..., description="Encoding latency in ms")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_encoder()
    yield


app = FastAPI(title="V-JEPA Encoding Service", lifespan=lifespan)


@app.get("/health")
async def health():
    return {
        "status": "ok" if _encoder is not None else "loading",
        "model": VJEPA_MODEL,
        "device": str(_device),
    }


@app.post("/api/vjepa/encode", response_model=EncodeResponse)
async def encode(req: EncodeRequest):
    """Encode 16 frames into a 768-dim scene vector."""
    if _encoder is None:
        return {"error": "Model not loaded"}, 503

    t0 = time.time()
    transform = _get_transform(req.resolution)

    # Decode and transform frames
    tensors = []
    for b64 in req.frames_b64:
        img_bytes = base64.b64decode(b64)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        tensors.append(transform(img))

    # Stack into video tensor: (1, 3, N, H, W)
    video = torch.stack(tensors, dim=1).unsqueeze(0).to(_device)

    # Encode
    with torch.no_grad():
        feat = _encoder(video)

    # Average across temporal dimension → 768-dim vector
    vector = feat.mean(dim=1).squeeze(0).cpu().numpy()

    latency_ms = (time.time() - t0) * 1000
    logger.debug(
        "Encoded %d frames (%dpx) in %.0fms",
        len(req.frames_b64),
        req.resolution,
        latency_ms,
    )

    return EncodeResponse(
        vector=vector.tolist(),
        latency_ms=round(latency_ms, 1),
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    port = int(os.environ.get("VJEPA_PORT", "11566"))
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    logger.info("Starting V-JEPA service on port %d", port)
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
