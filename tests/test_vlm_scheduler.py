"""VLM scheduler tests — fairness, concurrency, stale-work dropping, anomaly priority.

Tests target the dispatcher-based design where submit() enqueues work and
awaits its own future, a central dispatcher thread picks items, and worker
threads execute VLM calls.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from cortex.orchestrator.vlm_scheduler import (
    VlmScheduler,
    get_vlm_scheduler,
    reset_vlm_scheduler,
)


@pytest.fixture(autouse=True)
def _reset():
    reset_vlm_scheduler()
    yield
    reset_vlm_scheduler()


def _fake_describe(
    image_b64: str, prompt: str, max_tokens: int = 512, temperature: float = 0.1
) -> dict:
    return {"text": f"described:{prompt[:20]}", "latency_ms": 100.0, "model": "test"}


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------


class TestVlmSchedulerConcurrency:
    def test_max_concurrency_bounded(self):
        """At most max_concurrency VLM calls execute simultaneously."""
        peak = 0
        active = 0

        def _tracking_describe(image_b64, prompt, max_tokens=512, temperature=0.1):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            time.sleep(0.15)
            active -= 1
            return {"text": "ok", "latency_ms": 50.0, "model": "test"}

        async def _run():
            sched = VlmScheduler(
                max_concurrency=2,
                cooldown_seconds=0.0,
                describe_fn=_tracking_describe,
            )
            try:
                tasks = [
                    asyncio.create_task(sched.submit(f"cam-{i}", "img", f"prompt-{i}"))
                    for i in range(6)
                ]
                results = await asyncio.gather(*tasks)
                assert len(results) == 6
                assert peak <= 2, f"Peak concurrency {peak} exceeded max 2"
            finally:
                sched.shutdown()

        asyncio.run(_run())


# ---------------------------------------------------------------------------
# Fairness
# ---------------------------------------------------------------------------


class TestVlmSchedulerFairness:
    def test_fairness_no_camera_dominates(self):
        """With 2 cameras submitting equal work, both get served."""
        served: list[str] = []

        def _tracking_describe(image_b64, prompt, max_tokens=512, temperature=0.1):
            served.append(prompt.split(":")[-1])
            time.sleep(0.05)
            return {"text": "ok", "latency_ms": 10.0, "model": "test"}

        async def run():
            sched = VlmScheduler(
                max_concurrency=1,
                cooldown_seconds=0.0,
                describe_fn=_tracking_describe,
            )
            try:
                tasks = []
                for cam in ["cam-a", "cam-b", "cam-a", "cam-b"]:
                    tasks.append(
                        asyncio.create_task(sched.submit(cam, "img", f"prompt:{cam}"))
                    )
                await asyncio.gather(*tasks)

                assert len(served) == 4
                assert "cam-a" in served
                assert "cam-b" in served
            finally:
                sched.shutdown()

        asyncio.run(run())

    def test_concurrency_setting(self):
        sched = VlmScheduler(max_concurrency=2)
        assert sched._max_concurrency == 2
        sched.shutdown()


# ---------------------------------------------------------------------------
# Stale dropping
# ---------------------------------------------------------------------------


class TestVlmSchedulerStaleDropping:
    def test_stale_work_dropped(self):
        """Work older than stale_threshold is dropped, not executed."""

        def _counting_describe(image_b64, prompt, max_tokens=512, temperature=0.1):
            return {"text": "ok", "latency_ms": 10.0, "model": "test"}

        sched = VlmScheduler(
            max_concurrency=1,
            cooldown_seconds=10.0,  # block dispatch so item ages out
            stale_threshold_seconds=0.05,
            describe_fn=_counting_describe,
        )

        async def run():
            try:
                # Seed last_call_time so cooldown blocks dispatch.
                with sched._cv:
                    sched._last_call_time["cam-stale"] = time.monotonic()
                    sched._cv.notify_all()

                result = await asyncio.wait_for(
                    sched.submit("cam-stale", "img", "stale prompt"),
                    timeout=5.0,
                )
                assert "ERROR" in result.get("text", "")
            finally:
                sched.shutdown()

        asyncio.run(run())

        stats = sched.stats()
        assert stats["dropped_stale"] >= 1


# ---------------------------------------------------------------------------
# Cooldown
# ---------------------------------------------------------------------------


class TestVlmSchedulerCooldown:
    def test_cooldown_enforces_minimum_gap(self):
        """Per-camera cooldown enforces minimum gap between calls for the same camera."""
        call_times: list[float] = []

        def _recording_describe(image_b64, prompt, max_tokens=512, temperature=0.1):
            call_times.append(time.monotonic())
            time.sleep(0.01)
            return {"text": "ok", "latency_ms": 10.0, "model": "test"}

        async def run():
            sched = VlmScheduler(
                max_concurrency=1,
                cooldown_seconds=0.2,
                describe_fn=_recording_describe,
            )
            try:
                for i in range(3):
                    await sched.submit("cam-a", "img", f"prompt-{i}")

                assert len(call_times) == 3
                gap1 = call_times[1] - call_times[0]
                gap2 = call_times[2] - call_times[1]
                assert gap1 >= 0.15, f"Gap1 {gap1:.3f}s < 0.15s"
                assert gap2 >= 0.15, f"Gap2 {gap2:.3f}s < 0.15s"
            finally:
                sched.shutdown()

        asyncio.run(run())


# ---------------------------------------------------------------------------
# Anomaly priority
# ---------------------------------------------------------------------------


class TestVlmSchedulerAnomalyPriority:
    def test_anomaly_picked_before_normal(self):
        """Anomaly items are dequeued before normal items for the same camera."""
        served_order: list[str] = []

        def _ordered_describe(image_b64, prompt, max_tokens=512, temperature=0.1):
            served_order.append(prompt)
            time.sleep(0.05)
            return {"text": "ok", "latency_ms": 10.0, "model": "test"}

        async def run():
            sched = VlmScheduler(
                max_concurrency=1,
                cooldown_seconds=0.3,  # block dispatch so both items queue up
                describe_fn=_ordered_describe,
            )
            try:
                # Seed cooldown to block both items.
                with sched._cv:
                    sched._last_call_time["cam-a"] = time.monotonic()
                    sched._cv.notify_all()

                normal_task = asyncio.create_task(
                    sched.submit("cam-a", "img", "normal", is_anomaly=False)
                )
                await asyncio.sleep(0)
                anomaly_task = asyncio.create_task(
                    sched.submit("cam-a", "img", "anomaly", is_anomaly=True)
                )
                await asyncio.sleep(0)

                # Clear cooldown — dispatcher will pick anomaly first.
                with sched._cv:
                    sched._last_call_time["cam-a"] = 0.0
                    sched._cv.notify_all()

                await asyncio.gather(normal_task, anomaly_task)

                assert len(served_order) == 2
                assert served_order[0] == "anomaly", (
                    f"Expected anomaly first, got {served_order}"
                )
            finally:
                sched.shutdown()

        asyncio.run(run())


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------


class TestVlmSchedulerSingleton:
    def test_singleton_get_and_reset(self):
        s1 = get_vlm_scheduler()
        s2 = get_vlm_scheduler()
        assert s1 is s2

        reset_vlm_scheduler()
        s3 = get_vlm_scheduler()
        assert s3 is not s1

    def test_scheduler_stats(self):
        scheduler = VlmScheduler()
        stats = scheduler.stats()
        assert "dropped_stale" in stats
        assert "dropped_cooldown" in stats
        assert "completed" in stats
        assert "queue_depth" in stats
        assert "active_cameras" in stats
        assert "dropped_overload" in stats
        assert "queue_capacity" in stats
        assert "inflight" in stats
        scheduler.shutdown()


# ---------------------------------------------------------------------------
# Result ownership
# ---------------------------------------------------------------------------


class TestVlmSchedulerResultOwnership:
    """Each caller gets its own item's result, not another caller's."""

    def test_each_caller_gets_own_result(self):
        def _echo_describe(image_b64, prompt, max_tokens=512, temperature=0.1):
            time.sleep(0.02)
            return {"text": prompt, "latency_ms": 10.0, "model": "test"}

        async def run():
            sched = VlmScheduler(
                max_concurrency=2,
                cooldown_seconds=0.0,
                describe_fn=_echo_describe,
            )
            try:
                tasks = [
                    asyncio.create_task(sched.submit(f"cam-{i}", "img", f"result-{i}"))
                    for i in range(4)
                ]
                results = await asyncio.gather(*tasks)

                for i, result in enumerate(results):
                    assert result["text"] == f"result-{i}", (
                        f"Caller {i} got wrong result: {result['text']}"
                    )
            finally:
                sched.shutdown()

        asyncio.run(run())


# ---------------------------------------------------------------------------
# Cleanup / cancellation
# ---------------------------------------------------------------------------


class TestVlmSchedulerCleanup:
    def test_cancelled_item_removed_from_queue(self):
        def _slow_describe(image_b64, prompt, max_tokens=512, temperature=0.1):
            time.sleep(5)
            return {"text": "ok", "latency_ms": 10.0, "model": "test"}

        async def run():
            sched = VlmScheduler(
                max_concurrency=1,
                cooldown_seconds=0.0,
                describe_fn=_slow_describe,
            )
            try:
                task = asyncio.create_task(sched.submit("cam-a", "img", "will-cancel"))
                await asyncio.sleep(0.05)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            finally:
                sched.shutdown()

    def test_shutdown_resolves_pending_items(self):
        """shutdown() must resolve all pending futures so no caller hangs."""

        async def run():
            sched = VlmScheduler(
                max_concurrency=1,
                cooldown_seconds=10.0,  # block dispatch
                describe_fn=_fake_describe,
            )

            # Seed cooldown so items stay queued.
            with sched._cv:
                sched._last_call_time["cam-a"] = time.monotonic()
                sched._cv.notify_all()

            task = asyncio.create_task(sched.submit("cam-a", "img", "pending"))
            await asyncio.sleep(0.05)

            sched.shutdown(wait=True)

            result = await asyncio.wait_for(task, timeout=2.0)
            assert "ERROR" in result.get("text", "")

        asyncio.run(run())


# ---------------------------------------------------------------------------
# Backpressure / admission
# ---------------------------------------------------------------------------


class TestVlmSchedulerBackpressure:
    def test_normal_rejected_when_queue_full(self):
        """Normal work is rejected immediately when queue is at capacity."""
        sched = VlmScheduler(
            max_concurrency=1,
            cooldown_seconds=10.0,  # block dispatch
            max_queue_size=2,
            describe_fn=_fake_describe,
        )

        try:
            # Seed cooldown to prevent dispatch.
            with sched._cv:
                sched._last_call_time["cam-a"] = time.monotonic()
                sched._last_call_time["cam-b"] = time.monotonic()
                sched._last_call_time["cam-c"] = time.monotonic()
                sched._cv.notify_all()

            async def run():
                t1 = asyncio.create_task(sched.submit("cam-a", "img", "p1"))
                t2 = asyncio.create_task(sched.submit("cam-b", "img", "p2"))
                await asyncio.sleep(0.05)  # let them enqueue

                # Queue is now full (size=2). Next normal submit should be rejected.
                result = await sched.submit("cam-c", "img", "p3")
                assert "overloaded" in result.get("text", "").lower()

                stats = sched.stats()
                assert stats["dropped_overload"] >= 1

                # Cancel the pending tasks.
                t1.cancel()
                t2.cancel()
                for t in [t1, t2]:
                    try:
                        await t
                    except asyncio.CancelledError:
                        pass

            asyncio.run(run())
        finally:
            sched.shutdown()

    def test_anomaly_evicts_normal_when_queue_full(self):
        """Anomaly work evicts the oldest normal item when queue is full."""
        sched = VlmScheduler(
            max_concurrency=1,
            cooldown_seconds=10.0,
            max_queue_size=2,
            describe_fn=_fake_describe,
        )

        try:
            with sched._cv:
                sched._last_call_time["cam-a"] = time.monotonic()
                sched._last_call_time["cam-b"] = time.monotonic()
                sched._last_call_time["cam-c"] = time.monotonic()
                sched._cv.notify_all()

            async def run():
                t1 = asyncio.create_task(
                    sched.submit("cam-a", "img", "normal-1", is_anomaly=False)
                )
                t2 = asyncio.create_task(
                    sched.submit("cam-b", "img", "normal-2", is_anomaly=False)
                )
                await asyncio.sleep(0.05)

                # Queue full of normals. Anomaly should evict oldest normal.
                t3 = asyncio.create_task(
                    sched.submit("cam-c", "img", "anomaly-1", is_anomaly=True)
                )
                await asyncio.sleep(0.05)

                # The evicted normal should have an error result.
                evicted_result = await asyncio.wait_for(t1, timeout=2.0)
                assert "evicted" in evicted_result.get("text", "").lower()

                stats = sched.stats()
                assert stats["dropped_overload"] >= 1

                t2.cancel()
                t3.cancel()
                for t in [t2, t3]:
                    try:
                        await t
                    except asyncio.CancelledError:
                        pass

            asyncio.run(run())
        finally:
            sched.shutdown()


# ---------------------------------------------------------------------------
# submit_sync
# ---------------------------------------------------------------------------


class TestVlmSchedulerSyncSubmit:
    def test_submit_sync_returns_result(self):
        sched = VlmScheduler(
            max_concurrency=1,
            cooldown_seconds=0.0,
            describe_fn=_fake_describe,
        )
        try:
            result = sched.submit_sync("cam-a", "img", "sync-prompt")
            assert "described" in result["text"]
        finally:
            sched.shutdown()


# ---------------------------------------------------------------------------
# Primary acceptance test
# ---------------------------------------------------------------------------


class TestVlmSchedulerRespectsFairnessAndConcurrency:
    def test_vlm_scheduler_respects_fairness_and_concurrency(self):
        """Bounded concurrency, no starvation, stale jobs dropped."""
        served: list[str] = []
        peak = 0
        active = 0

        def _controlled_describe(image_b64, prompt, max_tokens=512, temperature=0.1):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            served.append(prompt.split(":")[-1])
            time.sleep(0.08)
            active -= 1
            return {"text": "ok", "latency_ms": 50, "model": "test"}

        async def run():
            sched = VlmScheduler(
                max_concurrency=2,
                cooldown_seconds=0.0,
                stale_threshold_seconds=5.0,
                describe_fn=_controlled_describe,
            )
            try:
                tasks = []
                for cam in ["cam-a", "cam-b"] * 3:
                    tasks.append(
                        asyncio.create_task(
                            sched.submit(
                                cam,
                                "img",
                                f"prompt:{cam}",
                                is_anomaly=(cam == "cam-a"),
                            )
                        )
                    )

                await asyncio.gather(*tasks)

                assert peak <= 2, f"Peak concurrency {peak} exceeded max 2"
                assert "cam-a" in served
                assert "cam-b" in served

                stats = sched.stats()
                assert stats["completed"] == 6
            finally:
                sched.shutdown()

        asyncio.run(run())
