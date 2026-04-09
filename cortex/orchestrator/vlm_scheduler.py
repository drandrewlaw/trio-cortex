"""VLM-only scheduler with fixed policy controls.

Bounded concurrency, per-camera cooldown, round-robin fairness,
stale-work dropping, and anomaly/high-value priority.

Admission policy:
* Normal work: preserve existing queued items; reject new normal work when full.
* Anomaly work: when full, evict one pending normal item if possible; otherwise reject.

NOT a general-purpose scheduler — VLM calls only.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable

logger = logging.getLogger(__name__)

DEFAULT_MAX_CONCURRENCY: int = 3
DEFAULT_COOLDOWN_SECONDS: float = 10.0
DEFAULT_STALE_THRESHOLD_SECONDS: float = 60.0
DEFAULT_MAX_QUEUE_SIZE: int = 64


@dataclass
class _WorkItem:
    camera_id: str
    image_b64: str
    prompt: str
    max_tokens: int = 512
    temperature: float = 0.1
    enqueued_at: float = field(default_factory=time.monotonic)
    is_anomaly: bool = False
    result_future: concurrent.futures.Future = field(
        default_factory=concurrent.futures.Future,
        repr=False,
    )


class VlmScheduler:
    """Fixed-policy VLM scheduler with a central dispatcher.

    Policy controls (set at construction, not runtime):

    * ``max_concurrency``  — max simultaneous in-flight VLM calls
    * ``cooldown_seconds`` — minimum gap between VLM calls for the same camera
    * ``stale_threshold_seconds`` — drop work older than this
    * ``max_queue_size`` — max number of pending queued items
    * Fairness — round-robin across cameras so one cannot dominate
    * Priority — anomaly / high-value items jump ahead of normal

    Design:
    * ``submit()`` only enqueues work and awaits its own future
    * one dispatcher thread owns queue selection and dispatch
    * worker threads execute VLM calls and complete per-item futures
    """

    def __init__(
        self,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        stale_threshold_seconds: float = DEFAULT_STALE_THRESHOLD_SECONDS,
        max_queue_size: int = DEFAULT_MAX_QUEUE_SIZE,
        describe_fn: Callable[..., dict] | None = None,
    ) -> None:
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be > 0")
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be >= 0")
        if stale_threshold_seconds <= 0:
            raise ValueError("stale_threshold_seconds must be > 0")
        if max_queue_size <= 0:
            raise ValueError("max_queue_size must be > 0")

        self._max_concurrency = max_concurrency
        self._cooldown_seconds = cooldown_seconds
        self._stale_threshold_seconds = stale_threshold_seconds
        self._max_queue_size = max_queue_size
        self._describe_fn = describe_fn

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)

        self._queue: list[_WorkItem] = []
        self._last_call_time: dict[str, float] = {}
        self._camera_order: OrderedDict[str, None] = OrderedDict()

        self._inflight: int = 0
        self._stopped: bool = False

        self._stats_dropped_stale: int = 0
        self._stats_dropped_cooldown: int = 0
        self._stats_completed: int = 0
        self._stats_dropped_overload: int = 0

        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._max_concurrency,
            thread_name_prefix="vlm-scheduler",
        )
        self._dispatcher_thread = threading.Thread(
            target=self._dispatcher_main,
            name="vlm-dispatcher",
            daemon=True,
        )
        self._dispatcher_thread.start()

    def _get_describe_fn(self) -> Callable[..., dict]:
        if self._describe_fn is not None:
            return self._describe_fn
        from cortex.vlm_client import describe_frame

        return describe_frame

    def _error_result(self, text: str) -> dict:
        return {
            "text": text,
            "latency_ms": 0,
            "model": "scheduler",
        }

    def _set_result_locked(self, item: _WorkItem, result: dict) -> None:
        if not item.result_future.done():
            item.result_future.set_result(result)

    def _fail_item_locked(self, item: _WorkItem, text: str) -> None:
        self._set_result_locked(item, self._error_result(text))

    def _prune_cancelled_locked(self) -> None:
        kept: list[_WorkItem] = []
        for item in self._queue:
            if item.result_future.cancelled():
                continue
            kept.append(item)
        self._queue = kept

    def _prune_stale_locked(self, now: float) -> None:
        kept: list[_WorkItem] = []
        for item in self._queue:
            age = now - item.enqueued_at
            if age > self._stale_threshold_seconds:
                self._stats_dropped_stale += 1
                logger.info(
                    "VLM scheduler: dropped stale for camera=%s (age=%.1fs)",
                    item.camera_id,
                    age,
                )
                self._fail_item_locked(item, "ERROR: stale work item")
                continue
            kept.append(item)
        self._queue = kept

    def _find_oldest_pending_normal_idx_locked(self) -> int | None:
        oldest_idx: int | None = None
        oldest_ts: float | None = None

        for idx, item in enumerate(self._queue):
            if item.is_anomaly:
                continue
            if oldest_ts is None or item.enqueued_at < oldest_ts:
                oldest_ts = item.enqueued_at
                oldest_idx = idx

        return oldest_idx

    def _find_candidate_locked(
        self,
        camera_id: str,
        want_anomaly: bool,
        now: float,
    ) -> int | None:
        for idx, item in enumerate(self._queue):
            if item.camera_id != camera_id:
                continue
            if item.is_anomaly != want_anomaly:
                continue

            last = self._last_call_time.get(item.camera_id, 0.0)
            if (now - last) < self._cooldown_seconds:
                continue

            return idx
        return None

    def _pick_next_locked(self, now: float) -> _WorkItem | None:
        if not self._queue:
            return None

        fair_cameras = list(self._camera_order.keys())
        for want_anomaly in (True, False):
            for cam in fair_cameras:
                idx = self._find_candidate_locked(cam, want_anomaly, now)
                if idx is None:
                    continue

                item = self._queue.pop(idx)
                self._last_call_time[item.camera_id] = now
                self._camera_order.move_to_end(item.camera_id)
                return item
        return None

    def _next_wait_timeout_locked(self, now: float) -> float | None:
        """Return the next useful dispatcher wake-up timeout.

        None means "wait until a new submission or worker completion notifies us".
        """
        if self._stopped:
            return 0.0
        if not self._queue:
            return None

        waits: list[float] = []
        for item in self._queue:
            age = now - item.enqueued_at
            stale_in = self._stale_threshold_seconds - age
            if stale_in > 0:
                waits.append(stale_in)

            last = self._last_call_time.get(item.camera_id, 0.0)
            cooldown_in = self._cooldown_seconds - (now - last)
            if cooldown_in > 0:
                waits.append(cooldown_in)

        if not waits:
            return 0.05
        return max(0.05, min(waits))

    def _run_one(self, item: _WorkItem) -> None:
        try:
            if item.result_future.cancelled():
                return

            describe = self._get_describe_fn()
            result = describe(
                item.image_b64,
                item.prompt,
                item.max_tokens,
                item.temperature,
            )

            with self._cv:
                self._stats_completed += 1
                self._set_result_locked(item, result)
        except Exception as exc:
            logger.error("VLM scheduler execution error: %s", exc)
            with self._cv:
                self._set_result_locked(
                    item,
                    self._error_result(f"ERROR: {exc}"),
                )
        finally:
            with self._cv:
                self._inflight -= 1
                self._cv.notify_all()

    def _dispatcher_main(self) -> None:
        while True:
            item: _WorkItem | None = None

            with self._cv:
                while item is None:
                    if self._stopped:
                        return

                    now = time.monotonic()
                    self._prune_cancelled_locked()
                    self._prune_stale_locked(now)

                    if self._inflight >= self._max_concurrency:
                        self._cv.wait(timeout=0.1)
                        continue

                    item = self._pick_next_locked(now)
                    if item is not None:
                        self._inflight += 1
                        break

                    timeout = self._next_wait_timeout_locked(now)
                    self._cv.wait(timeout=timeout)

            self._executor.submit(self._run_one, item)

    def _enqueue_work(
        self,
        camera_id: str,
        image_b64: str,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        is_anomaly: bool,
    ) -> concurrent.futures.Future:
        item = _WorkItem(
            camera_id=camera_id,
            image_b64=image_b64,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            enqueued_at=time.monotonic(),
            is_anomaly=is_anomaly,
        )

        with self._cv:
            if self._stopped:
                item.result_future.set_result(
                    self._error_result("ERROR: scheduler is shut down")
                )
                return item.result_future

            if len(self._queue) >= self._max_queue_size:
                if is_anomaly:
                    victim_idx = self._find_oldest_pending_normal_idx_locked()
                    if victim_idx is not None:
                        victim = self._queue.pop(victim_idx)
                        self._stats_dropped_overload += 1
                        logger.info(
                            "VLM scheduler: evicted pending normal item for anomaly "
                            "(victim_camera=%s, anomaly_camera=%s)",
                            victim.camera_id,
                            camera_id,
                        )
                        self._fail_item_locked(
                            victim,
                            "ERROR: evicted to admit anomaly work",
                        )
                    else:
                        self._stats_dropped_overload += 1
                        item.result_future.set_result(
                            self._error_result(
                                "ERROR: scheduler overloaded; anomaly queue full"
                            )
                        )
                        return item.result_future
                else:
                    self._stats_dropped_overload += 1
                    item.result_future.set_result(
                        self._error_result("ERROR: scheduler overloaded")
                    )
                    return item.result_future

            self._queue.append(item)
            if camera_id not in self._camera_order:
                self._camera_order[camera_id] = None
            self._cv.notify_all()

        return item.result_future

    async def submit(
        self,
        camera_id: str,
        image_b64: str,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.1,
        is_anomaly: bool = False,
    ) -> dict:
        """Submit VLM work and await this item's result."""
        future = self._enqueue_work(
            camera_id,
            image_b64,
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            is_anomaly=is_anomaly,
        )
        try:
            return await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            with self._cv:
                future.cancel()
                self._prune_cancelled_locked()
                self._cv.notify_all()
            raise

    def submit_sync(
        self,
        camera_id: str,
        image_b64: str,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.1,
        is_anomaly: bool = False,
    ) -> dict:
        future = self._enqueue_work(
            camera_id,
            image_b64,
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            is_anomaly=is_anomaly,
        )
        return future.result()

    def shutdown(self, wait: bool = True) -> None:
        with self._cv:
            self._stopped = True
            pending = list(self._queue)
            self._queue.clear()
            for item in pending:
                self._set_result_locked(
                    item,
                    self._error_result("ERROR: scheduler is shut down"),
                )
            self._cv.notify_all()

        if wait and self._dispatcher_thread.is_alive():
            self._dispatcher_thread.join()

        self._executor.shutdown(wait=wait, cancel_futures=False)

    def queue_depth(self) -> int:
        with self._lock:
            return len(self._queue)

    def active_camera_count(self) -> int:
        with self._lock:
            return len(self._camera_order)

    def stats(self) -> dict:
        with self._lock:
            return {
                "dropped_stale": self._stats_dropped_stale,
                "dropped_cooldown": self._stats_dropped_cooldown,
                "completed": self._stats_completed,
                "dropped_overload": self._stats_dropped_overload,
                "queue_depth": len(self._queue),
                "queue_capacity": self._max_queue_size,
                "active_cameras": len(self._camera_order),
                "inflight": self._inflight,
            }


_scheduler: VlmScheduler | None = None


def get_vlm_scheduler() -> VlmScheduler:
    global _scheduler
    if _scheduler is None:
        _scheduler = VlmScheduler(
            max_queue_size=64,
        )
    return _scheduler


def reset_vlm_scheduler() -> None:
    global _scheduler
    if _scheduler is not None:
        _scheduler.shutdown(wait=True)
    _scheduler = None
