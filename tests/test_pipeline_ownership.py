"""Ownership and enforcement tests — TARGET contract.

These tests express the DESIRED invariants that the planned
CameraPipelineRegistry, ownership model, and fallback guards must satisfy.
They fail RED because that implementation does not exist yet.

Later tasks (2-13) turn these green with minimal surgery.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from cortex.orchestrator.analysis_bridge import AnalysisBridge
from cortex.orchestrator.stream_orchestrator import StreamOrchestrator
from cortex.stream.config import StreamSettings
from cortex.stream.manager import StreamManager


# =============================================================================
# Test doubles and helpers
# =============================================================================


class FakePipeline:
    """Lightweight pipeline stand-in that records lifecycle calls."""

    def __init__(self, camera_id: str, camera_name: str = ""):
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.initialized = False
        self.finish_calls = 0

    def init_components(self) -> None:
        self.initialized = True

    def finish(self) -> None:
        self.finish_calls += 1


class FakeProvider:
    """Minimal provider that reports connected after start()."""

    def __init__(self, source_url: str, media_buffer: Any, settings: Any):
        self.started = False
        self.stopped = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True

    def is_connected(self) -> bool:
        return self.started and not self.stopped


async def _noop_run(pipeline: Any, session: Any) -> None:
    """Stand-in for run_stream_session that never finishes."""
    await asyncio.sleep(10)


def _patch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Apply standard patches so tests avoid real pipelines and providers."""
    from cortex.orchestrator.camera_registry import reset_registry

    reset_registry()

    monkeypatch.setattr(
        "cortex.orchestrator.camera_registry._create_pipeline",
        lambda cid: FakePipeline(cid),
    )
    monkeypatch.setattr(
        "cortex.orchestrator.analysis_bridge.run_stream_session",
        _noop_run,
    )
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.YouTubeProvider",
        FakeProvider,
    )


def _make_orch() -> tuple[StreamOrchestrator, StreamManager, AnalysisBridge]:
    settings = StreamSettings(stream_max_sessions=50)
    manager = StreamManager(settings)
    bridge = AnalysisBridge()
    return StreamOrchestrator(manager, bridge, settings), manager, bridge


# =============================================================================
# 1. Same camera_id reuse — one owner
# =============================================================================


def test_same_camera_two_sessions_single_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two sessions with the same camera_id must share one pipeline owner.

    After implementation, the registry should ensure only one
    CameraOwnerRecord exists per camera_id, regardless of how many
    sessions attach.
    """
    _patch(monkeypatch)
    orch, _mgr, bridge = _make_orch()

    async def run() -> None:
        s1 = await orch.create_session(
            "https://youtube.com/watch?v=a1", camera_id="cam-X"
        )
        s2 = await orch.create_session(
            "https://youtube.com/watch?v=a2", camera_id="cam-X"
        )
        await orch.attach_analysis(s1.session_id, "cam-X")
        await orch.attach_analysis(s2.session_id, "cam-X")

        # TARGET: one owner per camera_id, not one per session
        from cortex.orchestrator.camera_registry import get_registry

        reg = get_registry()
        assert reg.owner_count() == 1, (
            "Expected exactly 1 owner for camera_id 'cam-X' after two attaches."
        )
        owner = reg.get_owner("cam-X")
        assert owner is not None
        assert owner.runtime.media_buffer is s1.media_buffer
        assert owner.runtime.analysis_task is not None
        assert len(owner.subscribers) == 2
        assert owner.runtime.media_buffer.consumer_count == 2
        assert bridge._tasks[s1.session_id] is owner.runtime.analysis_task
        assert bridge._tasks[s2.session_id] is owner.runtime.analysis_task

    asyncio.run(run())


# =============================================================================
# 2. Attach race — still one owner
# =============================================================================


def test_attach_race_single_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Concurrent attaches from different sessions on the same camera_id
    must still produce exactly one owner.
    """
    _patch(monkeypatch)
    orch, _mgr, bridge = _make_orch()

    async def run() -> None:
        sessions = []
        for i in range(5):
            s = await orch.create_session(
                f"https://youtube.com/watch?v=r{i}", camera_id="cam-race"
            )
            sessions.append(s)

        await asyncio.gather(
            *(orch.attach_analysis(s.session_id, "cam-race") for s in sessions)
        )

        from cortex.orchestrator.camera_registry import get_registry

        reg = get_registry()
        assert reg.owner_count() == 1, (
            "Race condition: concurrent attaches must still yield 1 owner."
        )
        owner = reg.get_owner("cam-race")
        assert owner is not None
        assert len(owner.subscribers) == 5

    asyncio.run(run())


# =============================================================================
# 3. Normalized-source collision rejection
# =============================================================================


def test_same_normalized_source_different_camera_ids_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two camera_ids that resolve to the same normalized source must be
    rejected by the registry (SourceCollisionError).
    """
    _patch(monkeypatch)

    async def run() -> None:
        from cortex.orchestrator.camera_registry import (
            CameraPipelineRegistry,
            SourceCollisionError,
        )

        registry = CameraPipelineRegistry()
        # First camera acquires the normalized source.
        registry.acquire(
            camera_id="cam-A",
            source_url="https://youtube.com/watch?v=dup1",
            pipeline=FakePipeline("cam-A"),
            media_buffer=None,
            normalized_source="youtube:dup1",
        )
        # Second camera with different camera_id but same normalized source must fail.
        with pytest.raises(SourceCollisionError):
            registry.acquire(
                camera_id="cam-B",
                source_url="https://youtube.com/watch?v=dup1",
                pipeline=FakePipeline("cam-B"),
                media_buffer=None,
                normalized_source="youtube:dup1",
            )

    asyncio.run(run())


# =============================================================================
# 4. Viewer attach/detach — subscriber-only updates
# =============================================================================


def test_viewer_attach_detach_subscriber_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Detaching one subscriber must NOT tear down the shared owner runtime.
    Only the last subscriber detachment may stop the owner.
    """
    _patch(monkeypatch)
    orch, _mgr, bridge = _make_orch()

    async def run() -> None:
        sessions = []
        for i in range(3):
            s = await orch.create_session(
                f"https://youtube.com/watch?v=v{i}", camera_id="cam-v"
            )
            sessions.append(s)
        for s in sessions:
            await orch.attach_analysis(s.session_id, "cam-v")

        from cortex.orchestrator.camera_registry import get_registry

        reg = get_registry()
        owner = reg.get_owner("cam-v")
        assert owner is not None
        assert len(owner.subscribers) == 3

        # Detach first subscriber — owner must survive
        await orch.detach_analysis(sessions[0].session_id)
        assert reg.get_owner("cam-v") is not None, (
            "Owner was torn down before last subscriber detached."
        )
        assert len(reg.get_owner("cam-v").subscribers) == 2

    asyncio.run(run())


# =============================================================================
# 5. Last-subscriber-only teardown
# =============================================================================


def test_last_subscriber_only_teardown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Owner pipeline.finish() must NOT be called until the last subscriber
    detaches.  Intermediate detachments are subscriber-only.
    """
    _patch(monkeypatch)
    orch, _mgr, bridge = _make_orch()

    async def run() -> None:
        sessions = []
        for i in range(3):
            s = await orch.create_session(
                f"https://youtube.com/watch?v=t{i}", camera_id="cam-t"
            )
            sessions.append(s)
        for s in sessions:
            await orch.attach_analysis(s.session_id, "cam-t")

        from cortex.orchestrator.camera_registry import get_registry

        reg = get_registry()
        owner = reg.get_owner("cam-t")
        assert owner is not None
        pipeline = owner.runtime.pipeline

        # Detach first subscriber — must NOT call finish
        await orch.detach_analysis(sessions[0].session_id)
        assert pipeline.finish_calls == 0, (
            "pipeline.finish() was called before the last subscriber detached."
        )

    asyncio.run(run())


# =============================================================================
# 6. Boot auto-start and session attach through same registry path
# =============================================================================


def test_boot_and_session_attach_share_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Boot auto-start (auto_analyze=True) and later session attach must
    route through the same registry so the second attach reuses the owner.
    """
    _patch(monkeypatch)
    orch, _mgr, bridge = _make_orch()

    async def run() -> None:
        # Boot auto-start
        await orch.create_session(
            "https://youtube.com/watch?v=boot",
            camera_id="cam-boot",
            auto_analyze=True,
        )
        # Later user attach
        user_session = await orch.create_session(
            "https://youtube.com/watch?v=user",
            camera_id="cam-boot",
        )
        await orch.attach_analysis(user_session.session_id, "cam-boot")

        from cortex.orchestrator.camera_registry import get_registry

        reg = get_registry()
        assert reg.owner_count() == 1, "Boot and user attach should share one owner."
        owner = reg.get_owner("cam-boot")
        assert owner is not None
        assert len(owner.subscribers) == 2

    asyncio.run(run())


# =============================================================================
# 7. Local VLM fallback forbidden
# =============================================================================


def test_local_vlm_fallback_forbidden() -> None:
    """The _describe_in_process code path must not exist in cortex.

    Task 10 must remove or hard-guard this function so that local heavy
    VLM inference is impossible.
    """
    from cortex import vlm_client

    assert not hasattr(vlm_client, "_describe_in_process"), (
        "cortex.vlm_client._describe_in_process still exists — "
        "local VLM fallback is forbidden. Remove in Task 10."
    )


# =============================================================================
# 8. Local V-JEPA fallback forbidden
# =============================================================================


def test_local_vjepa_fallback_forbidden() -> None:
    """The _load_vjepa2_from_torch_hub code path must not exist.

    Task 11 must remove or hard-guard this function so that per-pipeline
    local V-JEPA encoder loading is impossible.
    """
    import pipeline_unified

    assert not hasattr(pipeline_unified, "_load_vjepa2_from_torch_hub"), (
        "pipeline_unified._load_vjepa2_from_torch_hub still exists — "
        "local V-JEPA fallback is forbidden. Remove in Task 11."
    )


# =============================================================================
# 9. Local YOLO via shared YoloRuntime (counter.py restored)
# =============================================================================


def test_counter_module_exists() -> None:
    """cortex.counter must exist — PeopleCounter uses shared YoloRuntime.

    counter.py was restored: it no longer loads its own ONNX model but
    delegates detection to the shared YoloRuntime singleton. ByteTrack,
    Kalman, and LineZone tracking are provided by PeopleCounter.
    """
    import importlib

    assert importlib.util.find_spec("cortex.counter"), (
        "cortex.counter module must exist — PeopleCounter provides tracking."
    )


def test_cortex_detector_uses_people_counter() -> None:
    """cortex.detector uses PeopleCounter from cortex.counter for tracking.

    detector.py initializes a PeopleCounter (shared YoloRuntime backend)
    for counting with ByteTrack + Kalman smoothing.
    """
    import cortex.detector as detector_mod
    import inspect

    source = inspect.getsource(detector_mod)
    assert "PeopleCounter" in source, (
        "cortex.detector should use PeopleCounter for tracking."
    )
    assert "trio_core" not in source, "cortex.detector must not import from trio_core."


def test_calibration_accepts_people_counter() -> None:
    """cortex.calibration accepts both PeopleCounter and detect_fn callable.

    calibrate_counter supports passing a PeopleCounter instance directly
    (resets tracker state for per-frame calibration) or a generic detect_fn.
    """
    import cortex.calibration as cal_mod
    import inspect

    source = inspect.getsource(cal_mod)
    sig = inspect.signature(cal_mod.calibrate_counter)
    first_param = list(sig.parameters.values())[0]
    assert first_param.name == "detect_fn_or_counter", (
        f"calibrate_counter first param should be 'detect_fn_or_counter', "
        f"got '{first_param.name}'"
    )


# =============================================================================
# 10. Enforcement metrics presence
# =============================================================================


def test_enforcement_metrics_exist() -> None:
    """The metrics module must expose enforcement counters after Task 5."""
    from cortex.metrics import get_metrics

    m = get_metrics("cam-check")
    for name in (
        "dedup_prevented",
        "source_collision_rejected",
        "fallback_rejected",
    ):
        assert hasattr(m, name) or hasattr(m, f"increment_{name}"), (
            f"cortex.metrics missing enforcement counter '{name}'. Add in Task 5."
        )


# =============================================================================
# 11. Registry lookup by camera_id
# =============================================================================


def test_registry_lookup_by_camera_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """The registry must support get_owner(camera_id) after Task 2."""
    _patch(monkeypatch)
    orch, _mgr, bridge = _make_orch()

    async def run() -> None:
        s = await orch.create_session(
            "https://youtube.com/watch?v=lookup", camera_id="cam-look"
        )
        await orch.attach_analysis(s.session_id, "cam-look")

        from cortex.orchestrator.camera_registry import get_registry

        reg = get_registry()
        owner = reg.get_owner("cam-look")
        assert owner is not None, "Registry must return an owner for a known camera_id."
        assert owner.camera_id == "cam-look"

    asyncio.run(run())


# =============================================================================
# 12. Capability degradation is monotonic
# =============================================================================


def test_capability_ladder_reduces_functionality_only() -> None:
    """Capability degradation must only remove work and never climb back up."""
    import pipeline_unified
    from cortex.metrics import get_metrics

    pipeline = pipeline_unified.UnifiedPipeline("cam-capability-ladder", "Capability")
    metrics = get_metrics("cam-capability-ladder")

    assert pipeline.capability_level == "FULL"
    assert metrics.report()["gauges"]["capability_level"] == "FULL"
    assert pipeline._allows_detection() is True
    assert pipeline._allows_vjepa() is True
    assert pipeline._allows_vlm() is True

    pipeline._handle_service_failure("vlm", "remote VLM unavailable")
    assert pipeline.capability_level == "NO_VLM"
    assert metrics.report()["gauges"]["capability_level"] == "NO_VLM"
    assert pipeline._allows_detection() is True
    assert pipeline._allows_vjepa() is True
    assert pipeline._allows_vlm() is False

    pipeline._degrade_capability("FULL", "attempted recovery")
    assert pipeline.capability_level == "NO_VLM"

    pipeline._handle_service_failure("vjepa", "shared encoder unavailable")
    assert pipeline.capability_level == "DETECTION_ONLY"
    assert metrics.report()["gauges"]["capability_level"] == "DETECTION_ONLY"
    assert pipeline._allows_detection() is True
    assert pipeline._allows_vjepa() is False
    assert pipeline._allows_vlm() is False

    pipeline._degrade_capability("NO_VLM", "attempted recovery")
    assert pipeline.capability_level == "DETECTION_ONLY"

    pipeline._handle_service_failure("yolo", "shared detector unavailable")
    assert pipeline.capability_level == "STREAM_ONLY"
    assert metrics.report()["gauges"]["capability_level"] == "STREAM_ONLY"
    assert pipeline._allows_detection() is False
    assert pipeline._allows_vjepa() is False
    assert pipeline._allows_vlm() is False

    pipeline._degrade_capability("FULL", "forbidden recovery")
    assert pipeline.capability_level == "STREAM_ONLY"
    assert metrics.report()["counters"]["fallback_rejected"] == 3
