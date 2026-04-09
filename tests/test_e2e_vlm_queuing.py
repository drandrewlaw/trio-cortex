from __future__ import annotations

import asyncio
import time
import threading

import pytest

from cortex.orchestrator.vlm_scheduler import (
    VlmScheduler,
    reset_vlm_scheduler,
)


@pytest.fixture(autouse=True)
def _reset():
    reset_vlm_scheduler()
    yield
    reset_vlm_scheduler()


def test_vlm_scheduler_10_cameras_bounded_concurrency():
    peak = 0
    active = 0
    lock = threading.Lock()

    def _tracking_describe(image_b64, prompt, max_tokens=512, temperature=0.1):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return {"text": "ok", "latency_ms": 50.0, "model": "test"}

    async def _run():
        sched = VlmScheduler(
            max_concurrency=3,
            cooldown_seconds=0.0,
            describe_fn=_tracking_describe,
        )
        try:
            tasks = [
                asyncio.create_task(sched.submit(f"cam-{i}", "img", f"prompt-{i}"))
                for i in range(10)
            ]
            results = await asyncio.gather(*tasks)
            assert len(results) == 10
            assert peak <= 3, f"Peak concurrency {peak} exceeded max 3"
            assert sched.stats()["completed"] == 10
        finally:
            sched.shutdown()

    asyncio.run(_run())


def test_vlm_scheduler_10_cameras_fairness():
    served_cameras: list[str] = []
    peak = 0
    active = 0
    lock = threading.Lock()

    def _tracking_describe(image_b64, prompt, max_tokens=512, temperature=0.1):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        served_cameras.append(prompt.split(":")[-1])
        time.sleep(0.05)
        with lock:
            active -= 1
        return {"text": "ok", "latency_ms": 50.0, "model": "test"}

    async def _run():
        sched = VlmScheduler(
            max_concurrency=2,
            cooldown_seconds=0.0,
            describe_fn=_tracking_describe,
        )
        try:
            tasks = []
            for cam_idx in range(5):
                cam = f"cam-{cam_idx}"
                for _ in range(2):
                    tasks.append(
                        asyncio.create_task(sched.submit(cam, "img", f"prompt:{cam}"))
                    )
            await asyncio.gather(*tasks)

            assert len(served_cameras) == 10
            assert peak <= 2, f"Peak concurrency {peak} exceeded max 2"
            unique_cameras = set(served_cameras)
            assert len(unique_cameras) == 5, (
                f"Expected all 5 cameras served, got {unique_cameras}"
            )
        finally:
            sched.shutdown()

    asyncio.run(_run())


def test_vlm_scheduler_respects_max_concurrency_with_slow_calls():
    timestamps: list[tuple[float, float]] = []
    lock = threading.Lock()

    def _slow_describe(image_b64, prompt, max_tokens=512, temperature=0.1):
        start = time.monotonic()
        time.sleep(0.2)
        end = time.monotonic()
        with lock:
            timestamps.append((start, end))
        return {"text": "ok", "latency_ms": 200.0, "model": "test"}

    async def _run():
        sched = VlmScheduler(
            max_concurrency=2,
            cooldown_seconds=0.0,
            describe_fn=_slow_describe,
        )
        try:
            tasks = [
                asyncio.create_task(sched.submit(f"cam-{i}", "img", f"prompt-{i}"))
                for i in range(6)
            ]
            results = await asyncio.gather(*tasks)
            assert len(results) == 6
        finally:
            sched.shutdown()

    asyncio.run(_run())

    events: list[tuple[float, int]] = []
    for start, end in timestamps:
        events.append((start, 1))
        events.append((end, -1))
    events.sort(key=lambda e: (e[0], e[1]))

    concurrent = 0
    peak = 0
    for _, delta in events:
        concurrent += delta
        peak = max(peak, concurrent)
    assert peak <= 2, f"Sweep-line peak concurrency {peak} exceeded max 2"


def test_vlm_scheduler_queue_rejects_when_full():
    def _fake_describe(image_b64, prompt, max_tokens=512, temperature=0.1):
        return {"text": "ok", "latency_ms": 10.0, "model": "test"}

    sched = VlmScheduler(
        max_concurrency=1,
        cooldown_seconds=10.0,
        max_queue_size=3,
        describe_fn=_fake_describe,
    )

    try:
        with sched._cv:
            for i in range(5):
                sched._last_call_time[f"cam-{i}"] = time.monotonic()
            sched._cv.notify_all()

        async def _run():
            tasks = [
                asyncio.create_task(sched.submit(f"cam-{i}", "img", f"prompt-{i}"))
                for i in range(5)
            ]
            done, pending = await asyncio.wait(tasks, timeout=1.0)

            results = [t.result() for t in done]
            overloaded = [
                r for r in results if "overloaded" in r.get("text", "").lower()
            ]
            assert len(overloaded) >= 1, f"Expected overload rejections, got {results}"

            stats = sched.stats()
            assert stats["dropped_overload"] >= 1

            for t in pending:
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass

        asyncio.run(_run())
    finally:
        sched.shutdown()


def test_vlm_scheduler_anomaly_priority_over_normal():
    served_order: list[str] = []

    def _ordered_describe(image_b64, prompt, max_tokens=512, temperature=0.1):
        served_order.append(prompt)
        time.sleep(0.05)
        return {"text": "ok", "latency_ms": 10.0, "model": "test"}

    async def _run():
        sched = VlmScheduler(
            max_concurrency=1,
            cooldown_seconds=0.3,
            describe_fn=_ordered_describe,
        )
        try:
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

    asyncio.run(_run())
