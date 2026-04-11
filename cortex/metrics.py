"""Pipeline Metrics — per-stage observability for video analytics pipeline.

Each pipeline stage emits metrics that help diagnose:
- Is this stage working?
- Is it fast enough?
- Is the output quality good?

Inspired by Frigate NVR, NVIDIA DeepStream, and MLOps observability best practices.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from threading import Lock

from cortex._singletons import Singleton

logger = logging.getLogger("cortex.metrics")

# Max samples to keep for histograms
MAX_SAMPLES = 500
CAPABILITY_LEVELS: tuple[str, ...] = (
    "FULL",
    "NO_VLM",
    "DETECTION_ONLY",
    "STREAM_ONLY",
)
_CAPABILITY_RANK = {level: idx for idx, level in enumerate(CAPABILITY_LEVELS)}


def capability_rank(level: str) -> int:
    """Return the monotonic rank for a capability level."""
    try:
        return _CAPABILITY_RANK[level]
    except KeyError as exc:
        raise ValueError(f"Unknown capability level: {level}") from exc


@dataclass
class StageMetrics:
    """Metrics for a single pipeline stage."""

    name: str
    calls: int = 0
    errors: int = 0
    total_ms: float = 0.0
    _latencies: deque = field(default_factory=lambda: deque(maxlen=MAX_SAMPLES))

    def record(self, latency_ms: float, error: bool = False):
        self.calls += 1
        self.total_ms += latency_ms
        self._latencies.append(latency_ms)
        if error:
            self.errors += 1

    @property
    def avg_ms(self) -> float:
        return self.total_ms / max(self.calls, 1)

    @property
    def p50_ms(self) -> float:
        if not self._latencies:
            return 0
        s = sorted(self._latencies)
        return s[len(s) // 2]

    @property
    def p99_ms(self) -> float:
        if not self._latencies:
            return 0
        s = sorted(self._latencies)
        return s[int(len(s) * 0.99)]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "calls": self.calls,
            "errors": self.errors,
            "avg_ms": round(self.avg_ms, 1),
            "p50_ms": round(self.p50_ms, 1),
            "p99_ms": round(self.p99_ms, 1),
        }


class PipelineMetrics:
    """Collects metrics across all pipeline stages for a single camera.

    Usage:
        metrics = PipelineMetrics("cam_home_front")

        with metrics.measure("stream"):
            frame = capture_frame()

        with metrics.measure("yolo"):
            detections = yolo.detect(frame)

        metrics.record_gauge("yolo.detections", len(detections))
        metrics.record_gauge("yolo.confidence_avg", avg_conf)

        # Get all metrics
        report = metrics.report()
    """

    def __init__(self, camera_id: str):
        self.camera_id = camera_id
        self._stages: dict[str, StageMetrics] = {}
        self._gauges: dict[str, float | str] = {}
        self._counters: dict[str, int] = defaultdict(int)
        self._lock = Lock()
        self._start_time = time.time()

    def _get_stage(self, name: str) -> StageMetrics:
        if name not in self._stages:
            self._stages[name] = StageMetrics(name=name)
        return self._stages[name]

    class _Timer:
        def __init__(self, stage: StageMetrics):
            self.stage = stage
            self.t0 = 0.0

        def __enter__(self):
            self.t0 = time.monotonic()
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            elapsed = (time.monotonic() - self.t0) * 1000
            self.stage.record(elapsed, error=exc_type is not None)

    def measure(self, stage_name: str) -> _Timer:
        """Context manager to measure a pipeline stage's latency."""
        return self._Timer(self._get_stage(stage_name))

    def record_latency(self, stage_name: str, latency_ms: float, error: bool = False):
        """Manually record a latency measurement."""
        self._get_stage(stage_name).record(latency_ms, error)

    def record_gauge(self, name: str, value: float):
        """Record a point-in-time gauge value."""
        self._gauges[name] = value

    def increment(self, name: str, by: int = 1):
        """Increment a counter."""
        self._counters[name] += by

    def increment_dedup_prevented(self, by: int = 1):
        self.increment("dedup_prevented", by)

    def increment_source_collision_rejected(self, by: int = 1):
        """Increment counter for source collision rejections."""
        self.increment("source_collision_rejected", by)

    def increment_fallback_rejected(self, by: int = 1):
        """Increment counter for local fallback rejections."""
        self.increment("fallback_rejected", by)

    def set_capability_level(self, level: str):
        """Set the current capability level for this camera."""
        capability_rank(level)
        self._gauges["capability_level"] = level

    def set_active_owners(self, count: int):
        """Set the number of active owners for this camera."""
        self._gauges["active_owners"] = float(count)

    def set_subscriber_count(self, count: int):
        """Set the number of subscribers for this camera."""
        self._gauges["subscriber_count"] = float(count)

    def report(self) -> dict:
        """Generate full metrics report."""
        uptime = time.time() - self._start_time

        # Compute pipeline-level metrics
        total_calls = sum(s.calls for s in self._stages.values())
        total_errors = sum(s.errors for s in self._stages.values())

        # End-to-end latency (sum of all stages for last frame)
        e2e_avg = sum(s.avg_ms for s in self._stages.values())

        # Stage utilization (which stage takes the most time)
        stage_pcts = {}
        if e2e_avg > 0:
            for s in self._stages.values():
                stage_pcts[s.name] = round(s.avg_ms / e2e_avg * 100, 1)

        return {
            "camera_id": self.camera_id,
            "uptime_seconds": round(uptime),
            "pipeline": {
                "total_frames": self._counters.get("frames_processed", 0),
                "total_events": self._counters.get("events_stored", 0),
                "total_insights": self._counters.get("insights_generated", 0),
                "end_to_end_avg_ms": round(e2e_avg, 1),
                "error_rate_pct": round(total_errors / max(total_calls, 1) * 100, 2),
                "stage_utilization_pct": stage_pcts,
            },
            "stages": {name: s.to_dict() for name, s in self._stages.items()},
            "gauges": dict(self._gauges),
            "counters": dict(self._counters),
        }


# ---------------------------------------------------------------------------
# Global registry — one PipelineMetrics per camera
# ---------------------------------------------------------------------------

_metrics_registry = Singleton(dict)
_metrics_lock = Lock()


def get_metrics(camera_id: str) -> PipelineMetrics:
    registry = _metrics_registry.get()
    with _metrics_lock:
        if camera_id not in registry:
            registry[camera_id] = PipelineMetrics(camera_id)
        return registry[camera_id]


def all_metrics() -> dict[str, dict]:
    registry = _metrics_registry.get()
    with _metrics_lock:
        return {cid: m.report() for cid, m in registry.items()}


def save_metrics(path: str):
    """Save all metrics to JSON file (for cross-process access)."""
    import json
    from pathlib import Path

    data = all_metrics()
    if data:
        Path(path).write_text(json.dumps(data, indent=2, default=str))


def load_metrics(path: str) -> dict:
    """Load metrics from JSON file."""
    import json
    from pathlib import Path

    p = Path(path)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return {}
    return {}
