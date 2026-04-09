from __future__ import annotations

import base64

import cv2
import numpy as np
import torch
from dataclasses import dataclass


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
