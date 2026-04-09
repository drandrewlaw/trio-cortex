from __future__ import annotations

import threading

from cortex.inference.base import RuntimeStatus
from cortex.inference.vjepa import VjepaRuntime
from cortex.inference.yolo import YoloRuntime


class InferenceRuntime:
    """Thin compose layer combining YoloRuntime + VjepaRuntime."""

    def __init__(self) -> None:
        self.yolo = YoloRuntime()
        self.vjepa = VjepaRuntime()

    def status(self) -> RuntimeStatus:
        return RuntimeStatus(
            yolo_loaded=self.yolo.loaded,
            vjepa_loaded=self.vjepa.loaded,
            yolo_error=self.yolo.error,
            vjepa_error=self.vjepa.error,
            vjepa_device=self.vjepa.device,
        )

    def warmup(self) -> RuntimeStatus:
        try:
            self.yolo.ensure_loaded()
        except RuntimeError:
            pass
        try:
            self.vjepa.ensure_loaded()
        except RuntimeError:
            pass
        return self.status()

    # Backward-compatible delegates — existing callers use these directly
    def ensure_yolo_loaded(self):
        return self.yolo.ensure_loaded()

    def ensure_vjepa_loaded(self):
        return self.vjepa.ensure_loaded()

    def detect(self, frame_bgr):
        return self.yolo.detect(frame_bgr)

    def encode_scene(self, frames_bgr, *, resolution):
        return self.vjepa.encode_scene(frames_bgr, resolution=resolution)


_runtime: InferenceRuntime | None = None
_runtime_lock = threading.Lock()


def get_inference_runtime() -> InferenceRuntime:
    global _runtime
    if _runtime is not None:
        return _runtime
    with _runtime_lock:
        if _runtime is None:
            _runtime = InferenceRuntime()
    return _runtime


def warm_global_inference_runtime() -> RuntimeStatus:
    return get_inference_runtime().warmup()


def reset_inference_runtime() -> None:
    global _runtime
    with _runtime_lock:
        _runtime = None
