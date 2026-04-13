from __future__ import annotations

import base64
import os

import cv2
import numpy as np
import torch
from dataclasses import dataclass

# PyTorch defaults to 1 thread per CPU core, which causes massive idle CPU
# from GIL contention and CUDA sync polling.  Cap at max(total_cpus / 4, 1).
try:
    _total_cpus = os.cpu_count() or 1
    _capped = max(_total_cpus // 4, 1)
    if torch.get_num_threads() > _capped:
        torch.set_num_threads(_capped)
    if torch.get_num_interop_threads() > _capped:
        torch.set_num_interop_threads(_capped)
except (RuntimeError, ValueError):
    pass


@dataclass(slots=True)
class RuntimeStatus:
    yolo_loaded: bool
    vjepa_loaded: bool
    yolo_error: str | None = None
    vjepa_error: str | None = None
    vjepa_device: str | None = None


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def decode_base64_jpeg(image_b64: str) -> np.ndarray:
    data = base64.b64decode(image_b64)
    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Invalid image data")
    return frame
