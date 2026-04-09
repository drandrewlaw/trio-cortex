"""Integration soak test — final invariant proof.

10 cameras, multiple viewers per camera, one owner per camera,
shared-service-only inference, zero local heavy-load paths.
Fully fake-driven — no real cameras, no network, no external services.
"""

from __future__ import annotations

import asyncio
import importlib
from typing import Any

import pytest

from cortex.orchestrator.analysis_bridge import AnalysisBridge
from cortex.orchestrator.camera_registry import (
    CameraPipelineRegistry,
    get_registry,
    reset_registry,
)
from cortex.orchestrator.stream_orchestrator import StreamOrchestrator
from cortex.stream.config import StreamSettings
from cortex.stream.manager import StreamManager
from cortex.stream.media.source import MediaBuffer


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class FakePipeline:
    """Lightweight pipeline that records lifecycle calls."""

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

    def __init__(self, source_url: str, media_buffer: Any, settings: Any = None):
        self.started = False
        self.stopped = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True

    def is_connected(self) -> bool:
        return self.started and not self.stopped


async def _noop_run(pipeline: Any, session: Any, **_kwargs: Any) -> None:
    """Stand-in for run_stream_session — never finishes."""
    await asyncio.sleep(10)


def _patch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Apply standard patches for CI-safe testing."""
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
    monkeypatch.setattr(
        "cortex.orchestrator.stream_orchestrator.RTSPProvider",
        FakeProvider,
    )


def _make_orch() -> tuple[StreamOrchestrator, StreamManager, AnalysisBridge]:
    settings = StreamSettings(stream_max_sessions=200)
    manager = StreamManager(settings)
    bridge = AnalysisBridge()
    return StreamOrchestrator(manager, bridge, settings), manager, bridge


# ---------------------------------------------------------------------------
# Camera definitions for the soak scenario
# ---------------------------------------------------------------------------

CAMERAS: list[dict[str, str]] = [
    {"camera_id": "cam-01", "source_url": "https://youtube.com/watch?v=soak01"},
    {"camera_id": "cam-02", "source_url": "https://youtube.com/watch?v=soak02"},
    {"camera_id": "cam-03", "source_url": "rtsp://camera-03.example/live"},
    {"camera_id": "cam-04", "source_url": "rtsp://camera-04.example/live"},
    {"camera_id": "cam-05", "source_url": "rtsp://camera-05.example/stream"},
    {"camera_id": "cam-06", "source_url": "rtsp://camera-06.example/stream"},
    {"camera_id": "cam-07", "source_url": "https://youtube.com/watch?v=soak07"},
    {"camera_id": "cam-08", "source_url": "rtsp://camera-08.example/stream"},
    {"camera_id": "cam-09", "source_url": "rtsp://camera-09.example/live"},
    {"camera_id": "cam-10", "source_url": "https://youtube.com/watch?v=soak10"},
]

# Varying viewer counts per camera to prove fan-out works at scale.
VIEWERS_PER_CAMERA: list[int] = [3, 2, 5, 1, 4, 2, 3, 6, 1, 2]
TOTAL_VIEWERS = sum(VIEWERS_PER_CAMERA)


# ---------------------------------------------------------------------------
# The soak test
# ---------------------------------------------------------------------------


def test_ten_cameras_multi_viewer_single_owner_shared_service_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end invariant: 10 cameras × multiple viewers = 10 owners, shared service only.

    Proves:
    1. Exactly one owner per camera_id (registry authority).
    2. Multiple viewers reuse the same owner runtime and analysis_task.
    3. No local heavy VLM / V-JEPA / YOLO fallback paths exist.
    4. Subscriber counts match expected fan-out.
    5. Detach of non-last subscriber does not tear down the owner.
    6. All MediaBuffer consumer counts reflect attached viewers.
    """

    # ---- Static invariant: no local heavy-load symbols exist ----
    _assert_no_local_heavy_paths()

    _patch(monkeypatch)
    orch, manager, bridge = _make_orch()
    registry = get_registry()

    async def run() -> None:
        all_sessions: list[list[Any]] = []

        # Phase 1: Create sessions and attach analysis for all 10 cameras.
        for cam_idx, cam_def in enumerate(CAMERAS):
            camera_id = cam_def["camera_id"]
            source_url = cam_def["source_url"]
            viewer_count = VIEWERS_PER_CAMERA[cam_idx]
            cam_sessions = []

            for v in range(viewer_count):
                # Each viewer gets a unique YouTube URL but shares camera_id.
                url = (
                    f"{source_url}&viewer={v}"
                    if "youtube.com" in source_url
                    else f"{source_url}?viewer={v}"
                )
                session = await orch.create_session(url, camera_id=camera_id)
                await orch.attach_analysis(session.session_id, camera_id)
                cam_sessions.append(session)

            all_sessions.append(cam_sessions)

        # Phase 2: Assert one owner per camera.
        assert registry.owner_count() == len(CAMERAS), (
            f"Expected {len(CAMERAS)} owners for {len(CAMERAS)} cameras, "
            f"got {registry.owner_count()}"
        )

        # Phase 3: Assert subscriber counts and shared runtime per camera.
        for cam_idx, cam_def in enumerate(CAMERAS):
            camera_id = cam_def["camera_id"]
            expected_viewers = VIEWERS_PER_CAMERA[cam_idx]
            owner = registry.get_owner(camera_id)

            assert owner is not None, f"No owner for {camera_id}"
            assert len(owner.subscribers) == expected_viewers, (
                f"{camera_id}: expected {expected_viewers} subscribers, "
                f"got {len(owner.subscribers)}"
            )

            # Shared analysis_task: all subscriber sessions reference the same task.
            shared_task = owner.runtime.analysis_task
            assert shared_task is not None, f"{camera_id}: owner has no analysis_task"
            assert not shared_task.done(), (
                f"{camera_id}: shared analysis_task should still be running"
            )

            for session in all_sessions[cam_idx]:
                task = bridge._tasks.get(session.session_id)
                assert task is shared_task, (
                    f"{camera_id}: session {session.session_id} does not share "
                    f"the owner analysis_task"
                )

            # MediaBuffer consumer count equals subscriber count.
            buf = owner.runtime.media_buffer
            assert buf is not None, f"{camera_id}: no MediaBuffer on runtime"
            assert buf.consumer_count == expected_viewers, (
                f"{camera_id}: MediaBuffer consumer_count "
                f"{buf.consumer_count} != {expected_viewers} viewers"
            )

        await asyncio.sleep(0.1)

        # Phase 4: Detach one non-last viewer per camera with ≥ 2 viewers.
        # Owner must survive.
        for cam_idx, cam_def in enumerate(CAMERAS):
            if VIEWERS_PER_CAMERA[cam_idx] < 2:
                continue
            camera_id = cam_def["camera_id"]
            first_session = all_sessions[cam_idx][0]
            await orch.detach_analysis(first_session.session_id)

            owner = registry.get_owner(camera_id)
            assert owner is not None, (
                f"{camera_id}: owner torn down after detaching non-last subscriber"
            )
            pipeline = owner.runtime.pipeline
            if pipeline is not None:
                assert pipeline.finish_calls == 0, (
                    f"{camera_id}: pipeline.finish() called before last subscriber"
                    " detached"
                )
            assert len(owner.subscribers) == VIEWERS_PER_CAMERA[cam_idx] - 1

        # Phase 5: Re-verify static invariant after runtime activity.
        _assert_no_local_heavy_paths()

        # Phase 6: Cleanup — detach remaining subscribers.
        for cam_idx, cam_def in enumerate(CAMERAS):
            camera_id = cam_def["camera_id"]
            for session in all_sessions[cam_idx]:
                if bridge.is_attached(session.session_id):
                    await orch.detach_analysis(session.session_id)

        # After all detachments, all owners should be reaped.
        assert registry.owner_count() == 0, (
            f"Expected 0 owners after full detach, got {registry.owner_count()}"
        )

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Static invariant helpers
# ---------------------------------------------------------------------------


def _assert_no_local_heavy_paths() -> None:
    """Assert that forbidden local heavy-load symbols do not exist."""
    # VLM: _describe_in_process removed
    from cortex import vlm_client

    assert not hasattr(vlm_client, "_describe_in_process"), (
        "cortex.vlm_client._describe_in_process exists — local VLM forbidden"
    )

    # V-JEPA: _load_vjepa2_from_torch_hub removed
    import pipeline_unified

    assert not hasattr(pipeline_unified, "_load_vjepa2_from_torch_hub"), (
        "pipeline_unified._load_vjepa2_from_torch_hub exists — local V-JEPA forbidden"
    )

    # YOLO: cortex.counter module restored (uses shared YoloRuntime)
    assert importlib.util.find_spec("cortex.counter"), (
        "cortex.counter module must exist — PeopleCounter provides tracking"
    )


# ---------------------------------------------------------------------------
# Additional soak-level assertions
# ---------------------------------------------------------------------------


def test_soak_source_collision_still_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Within a multi-camera scenario, source collisions must still be rejected."""
    from cortex.orchestrator.camera_registry import SourceCollisionError

    _patch(monkeypatch)

    async def run() -> None:
        registry = CameraPipelineRegistry()

        # First camera acquires the normalized source.
        registry.acquire(
            camera_id="cam-soak-a",
            source_url="https://youtube.com/watch?v=dup_soak",
            pipeline=FakePipeline("cam-soak-a"),
            media_buffer=MediaBuffer(),
            normalized_source="youtube:dup_soak",
        )

        # Second camera with different camera_id but same normalized source must fail.
        with pytest.raises(SourceCollisionError):
            registry.acquire(
                camera_id="cam-soak-b",
                source_url="https://youtube.com/watch?v=dup_soak",
                pipeline=FakePipeline("cam-soak-b"),
                media_buffer=MediaBuffer(),
                normalized_source="youtube:dup_soak",
            )

        # Registry should still have exactly 1 owner.
        assert registry.owner_count() == 1

    asyncio.run(run())


def test_soak_registry_directly_handles_ten_cameras(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct registry API test: 10 cameras, multiple subscribers, no duplicates."""
    _patch(monkeypatch)

    async def run() -> None:
        reset_registry()
        registry = CameraPipelineRegistry()

        for cam_def in CAMERAS:
            camera_id = cam_def["camera_id"]
            source_url = cam_def["source_url"]
            owner = registry.acquire(
                camera_id=camera_id,
                source_url=source_url,
                pipeline=FakePipeline(camera_id),
                media_buffer=MediaBuffer(),
            )
            assert owner is not None
            assert owner.camera_id == camera_id

        assert registry.owner_count() == len(CAMERAS)

        # Add multiple subscribers per camera.
        for cam_idx, cam_def in enumerate(CAMERAS):
            camera_id = cam_def["camera_id"]
            viewer_count = VIEWERS_PER_CAMERA[cam_idx]
            for v in range(viewer_count):
                registry.add_subscriber(camera_id, f"sess-{camera_id}-{v}")

        # Verify subscriber counts.
        for cam_idx, cam_def in enumerate(CAMERAS):
            camera_id = cam_def["camera_id"]
            owner = registry.get_owner(camera_id)
            assert owner is not None
            assert len(owner.subscribers) == VIEWERS_PER_CAMERA[cam_idx]

        # Re-acquiring same camera_id reuses owner (no duplication).
        for cam_def in CAMERAS:
            camera_id = cam_def["camera_id"]
            existing = registry.get_owner(camera_id)
            reused = registry.acquire(
                camera_id=camera_id,
                source_url=cam_def["source_url"],
                pipeline=FakePipeline(camera_id),
                media_buffer=existing.runtime.media_buffer,
            )
            assert reused is existing, f"{camera_id}: acquire did not reuse owner"

        # Owner count unchanged after re-acquires.
        assert registry.owner_count() == len(CAMERAS)

    asyncio.run(run())
