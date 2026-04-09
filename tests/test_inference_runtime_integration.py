from __future__ import annotations

import numpy as np

from cortex.stream.media.demux_worker import build_http_demux_cmd, build_rtsp_demux_cmd


def test_build_rtsp_demux_cmd_normalizes_analysis_stream() -> None:
    cmd = build_rtsp_demux_cmd(
        "rtsp://camera",
        analysis_width=640,
        analysis_height=360,
        analysis_fps=1.0,
    )

    assert "-c:v" in cmd
    assert "libx264" in cmd
    assert "copy" not in cmd
    assert "fps=1" in cmd[cmd.index("-vf") + 1]
    assert (
        "scale=640:360:force_original_aspect_ratio=decrease"
        in cmd[cmd.index("-vf") + 1]
    )
    assert "pad=640:360:(ow-iw)/2:(oh-ih)/2:black" in cmd[cmd.index("-vf") + 1]


def test_build_http_demux_cmd_normalizes_analysis_stream() -> None:
    cmd = build_http_demux_cmd(
        "https://cdn.example/live.m3u8",
        analysis_width=640,
        analysis_height=360,
        analysis_fps=2.0,
    )

    assert "-c:v" in cmd
    assert "libx264" in cmd
    assert "copy" not in cmd
    assert "fps=2" in cmd[cmd.index("-vf") + 1]


class _FakeDetectResult:
    def __init__(self, payload):
        self._payload = payload

    def to_payload(self):
        return dict(self._payload)


class _FakeRuntime:
    def __init__(self):
        self.detect_calls = []
        self.encode_calls = []
        self.fail_encode = False

    def detect(self, frame_bgr):
        self.detect_calls.append(frame_bgr.copy())
        return _FakeDetectResult(
            {
                "people_count": 1,
                "vehicle_count": 2,
                "by_class": {"person": 1, "car": 2},
                "crops_b64": [{"class": "person", "bbox": [1, 2, 3, 4]}],
                "elapsed_ms": 11,
            }
        )

    def encode_scene(self, frames_bgr, *, resolution):
        copied = [frame.copy() for frame in frames_bgr]
        self.encode_calls.append((copied, resolution))
        if self.fail_encode:
            raise RuntimeError("encode failed")
        return np.array([0.1, 0.2, 0.3], dtype=np.float32)


def test_pipeline_detect_uses_in_process_runtime() -> None:
    import pipeline_unified

    runtime = _FakeRuntime()
    pipeline = pipeline_unified.UnifiedPipeline("cam-detect", "Detect")
    pipeline.inference_runtime = runtime

    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    result = pipeline.detect(frame)

    assert runtime.detect_calls
    assert result["people_count"] == 1
    assert result["vehicle_count"] == 2
    assert result["crops_b64"][0]["bbox"] == [1, 2, 3, 4]


def test_vjepa_buffer_clears_only_on_success() -> None:
    import pipeline_unified

    runtime = _FakeRuntime()
    pipeline = pipeline_unified.UnifiedPipeline("cam-vjepa", "VJEPA")
    pipeline.inference_runtime = runtime
    pipeline.vjepa_encoder = True
    pipeline._vjepa_resolution = 384

    for idx in range(15):
        frame = np.full((4, 4, 3), idx, dtype=np.uint8)
        assert pipeline._vjepa_encode(frame) is None

    runtime.fail_encode = True
    failed_frame = np.full((4, 4, 3), 15, dtype=np.uint8)
    assert pipeline._vjepa_encode(failed_frame) is None
    assert len(pipeline.vjepa_frame_buffer) == 16

    runtime.fail_encode = False
    pipeline.capability_level = "FULL"
    pipeline.vjepa_encoder = True
    vector = pipeline._vjepa_encode(np.full((4, 4, 3), 16, dtype=np.uint8))
    assert np.allclose(vector, [0.1, 0.2, 0.3])
    assert len(runtime.encode_calls[-1][0]) == 16
    assert len(pipeline.vjepa_frame_buffer) == 0
