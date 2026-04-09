"""Test enforcement metrics integration.

These tests verify that enforcement metrics are incremented when
invariant events occur (dedup prevented, source collision rejected).
"""

from __future__ import annotations

import asyncio

import pytest


class FakePipeline:
    """Lightweight pipeline stand-in."""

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
    """Minimal provider."""

    def __init__(self, source_url: str, media_buffer, settings):
        self.started = False
        self.stopped = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True

    def is_connected(self) -> bool:
        return self.started and not self.stopped


async def _noop_run(pipeline, session) -> None:
    """Stand-in for run_stream_session."""
    await asyncio.sleep(10)


def _patch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Apply standard patches."""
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


def test_enforcement_metrics_dedup_prevented(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dedup prevented counter increments when owner is reused."""
    _patch(monkeypatch)

    from cortex.metrics import get_metrics
    from cortex.orchestrator.camera_registry import get_registry

    registry = get_registry()
    metrics = get_metrics("cam-dedup")

    assert metrics._counters.get("dedup_prevented", 0) == 0

    registry.acquire(
        camera_id="cam-dedup",
        source_url="https://youtube.com/watch?v=test",
        pipeline=FakePipeline("cam-dedup"),
        media_buffer=None,
    )

    from cortex.stream.media.source import MediaBuffer

    registry.acquire(
        camera_id="cam-dedup",
        source_url="https://youtube.com/watch?v=test",
        pipeline=FakePipeline("cam-dedup"),
        media_buffer=MediaBuffer(max_bytes=1000),
    )

    assert metrics._counters.get("dedup_prevented", 0) == 1


def test_enforcement_metrics_source_collision_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Source collision rejected counter increments on collision."""
    _patch(monkeypatch)

    from cortex.metrics import get_metrics
    from cortex.orchestrator.camera_registry import (
        SourceCollisionError,
        get_registry,
    )

    registry = get_registry()
    metrics = get_metrics("cam-collision")
    metrics2 = get_metrics("cam-collision-2")

    assert metrics._counters.get("source_collision_rejected", 0) == 0
    assert metrics2._counters.get("source_collision_rejected", 0) == 0

    registry.acquire(
        camera_id="cam-collision",
        source_url="https://youtube.com/watch?v=collision1",
        pipeline=FakePipeline("cam-collision"),
        media_buffer=None,
    )

    with pytest.raises(SourceCollisionError):
        registry.acquire(
            camera_id="cam-collision-2",
            source_url="https://youtube.com/watch?v=collision1&param=value",
            pipeline=FakePipeline("cam-collision-2"),
            media_buffer=None,
        )

    assert metrics2._counters.get("source_collision_rejected", 0) == 1


def test_enforcement_metrics_subscriber_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Subscriber count gauge updates when subscribers are added/removed."""
    _patch(monkeypatch)

    from cortex.metrics import get_metrics
    from cortex.orchestrator.camera_registry import get_registry

    registry = get_registry()
    metrics = get_metrics("cam-subscribers")

    assert metrics._gauges.get("subscriber_count", 0) == 0

    registry.acquire(
        camera_id="cam-subscribers",
        source_url="https://youtube.com/watch?v=sub",
        pipeline=FakePipeline("cam-subscribers"),
        media_buffer=None,
    )
    registry.add_subscriber("cam-subscribers", "session-1")
    registry.add_subscriber("cam-subscribers", "session-2")

    assert metrics._gauges.get("subscriber_count", 0) == 2

    registry.remove_subscriber("cam-subscribers", "session-1")

    assert metrics._gauges.get("subscriber_count", 0) == 1


def test_enforcement_metrics_active_owners(monkeypatch: pytest.MonkeyPatch) -> None:
    """Active owners gauge reflects owner state."""
    _patch(monkeypatch)

    from cortex.metrics import get_metrics
    from cortex.orchestrator.camera_registry import get_registry

    registry = get_registry()
    metrics = get_metrics("cam-owners")

    assert metrics._gauges.get("active_owners", 0) == 0

    registry.acquire(
        camera_id="cam-owners",
        source_url="https://youtube.com/watch?v=owners",
        pipeline=FakePipeline("cam-owners"),
        media_buffer=None,
    )
    registry.add_subscriber("cam-owners", "session-1")

    assert metrics._gauges.get("active_owners", 0) == 1

    registry.remove_subscriber("cam-owners", "session-1")

    assert metrics._gauges.get("active_owners", 0) == 0
