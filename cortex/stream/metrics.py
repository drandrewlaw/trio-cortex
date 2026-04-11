"""Stream metrics — optional Prometheus integration.

If prometheus_client is not installed, all metrics are no-ops.
All module-level functions accept *args/*kwargs to tolerate caller signature variations.
"""


def _normalize_label(value) -> str:
    if hasattr(value, "value"):
        return str(value.value)
    return str(value)


try:
    from prometheus_client import Counter, Gauge, Histogram, REGISTRY

    class StreamMetrics:
        """Encapsulates all stream Prometheus metrics."""

        def __init__(self) -> None:
            self.frames_received: Counter = Counter(
                "cortex_stream_frames_received",
                "Frames received",
                ["provider_type"],
            )
            self.frames_dropped: Counter = Counter(
                "cortex_stream_frames_dropped",
                "Frames dropped",
                ["provider_type"],
            )
            self.buffer_bytes: Gauge = Gauge(
                "cortex_stream_buffer_bytes",
                "Buffer size bytes",
                ["session_id"],
            )
            self.consumer_lag_frames: Gauge = Gauge(
                "cortex_stream_consumer_lag_frames",
                "Frames a consumer missed between get_frame calls",
                ["session_id"],
            )
            self.frame_latency: Histogram = Histogram(
                "cortex_stream_frame_latency_seconds",
                "Frame processing latency",
                ["provider_type"],
            )
            self.sessions_total: Counter = Counter(
                "cortex_stream_sessions_total",
                "Stream sessions by outcome",
                ["provider_type", "outcome"],
            )
            self.sessions_active: Gauge = Gauge(
                "cortex_stream_sessions_active",
                "Active stream sessions",
                ["provider_type"],
            )
            self.session_duration: Histogram = Histogram(
                "cortex_stream_session_duration_seconds",
                "Stream session durations",
                ["provider_type"],
            )
            self.stream_errors: Counter = Counter(
                "cortex_stream_errors_total",
                "Stream errors",
                ["provider_type", "error_type"],
            )
            self.session_state_gauge: Gauge = Gauge(
                "cortex_stream_session_state",
                "Session state",
                ["provider_type", "state"],
            )

        def record_frame_received(self, provider_type: str) -> None:
            self.frames_received.labels(
                provider_type=_normalize_label(provider_type)
            ).inc()

        def record_frame_dropped(self, provider_type: str) -> None:
            self.frames_dropped.labels(
                provider_type=_normalize_label(provider_type)
            ).inc()

        def update_buffer_bytes(self, session_id: str, nbytes: int) -> None:
            self.buffer_bytes.labels(session_id=str(session_id)).set(nbytes)

        def record_consumer_lag(self, session_id: str, lag_frames: int) -> None:
            self.consumer_lag_frames.labels(session_id=str(session_id)).set(lag_frames)

        def clear_buffer_bytes(self, session_id: str) -> None:
            self.buffer_bytes.labels(session_id=str(session_id)).set(0)

        def observe_frame_latency(self, provider_type: str, seconds: float) -> None:
            self.frame_latency.labels(
                provider_type=_normalize_label(provider_type)
            ).observe(seconds)

        def record_session_created(self, provider_type: str) -> None:
            provider_label = _normalize_label(provider_type)
            self.sessions_total.labels(
                provider_type=provider_label, outcome="success"
            ).inc()
            self.sessions_active.labels(provider_type=provider_label).inc()

        def record_session_closed(
            self, provider_type: str, duration: float | None = None
        ) -> None:
            provider_label = _normalize_label(provider_type)
            self.sessions_active.labels(provider_type=provider_label).dec()
            if duration is not None:
                self.session_duration.labels(provider_type=provider_label).observe(
                    duration
                )

        def record_session_failed(self, provider_type: str) -> None:
            provider_label = _normalize_label(provider_type)
            self.sessions_total.labels(
                provider_type=provider_label, outcome="failed"
            ).inc()
            self.stream_errors.labels(
                provider_type=provider_label, error_type="session_failed"
            ).inc()

        def record_stream_error(
            self, provider_type: str, error_type: str = "unknown"
        ) -> None:
            self.stream_errors.labels(
                provider_type=_normalize_label(provider_type),
                error_type=str(error_type),
            ).inc()

        def update_stream_session_state(self, provider_type: str, state: str) -> None:
            self.session_state_gauge.labels(
                provider_type=_normalize_label(provider_type),
                state=str(state),
            ).set(1)

        def update_stream_session_state_sync(
            self, provider_type: str, state: str
        ) -> None:
            self.update_stream_session_state(provider_type, state)

        def reset(self) -> None:
            """Reset all metric collectors for test isolation."""
            for attr_name in list(vars(self)):
                metric = getattr(self, attr_name)
                if hasattr(metric, "_name"):
                    try:
                        REGISTRY.unregister(metric)
                    except (KeyError, ValueError):
                        pass

    _metrics: StreamMetrics | None = None

    def get_stream_metrics() -> StreamMetrics:
        """Return the singleton StreamMetrics instance (lazy-init)."""
        global _metrics
        if _metrics is None:
            _metrics = StreamMetrics()
        return _metrics

    def record_frame_received(provider_type: str, *a, **kw) -> None:
        get_stream_metrics().record_frame_received(provider_type, *a, **kw)

    def record_frame_dropped(provider_type: str, *a, **kw) -> None:
        get_stream_metrics().record_frame_dropped(provider_type, *a, **kw)

    def update_buffer_bytes(session_id: str, nbytes: int, *a, **kw) -> None:
        get_stream_metrics().update_buffer_bytes(session_id, nbytes, *a, **kw)

    def record_consumer_lag(session_id: str, lag_frames: int, *a, **kw) -> None:
        get_stream_metrics().record_consumer_lag(session_id, lag_frames, *a, **kw)

    def clear_buffer_bytes(session_id: str, *a, **kw) -> None:
        get_stream_metrics().clear_buffer_bytes(session_id, *a, **kw)

    def observe_frame_latency(provider_type: str, seconds: float, *a, **kw) -> None:
        get_stream_metrics().observe_frame_latency(provider_type, seconds, *a, **kw)

    def record_session_created(provider_type, *a, **kw) -> None:
        get_stream_metrics().record_session_created(provider_type, *a, **kw)

    def record_session_closed(
        provider_type, duration: float | None = None, *a, **kw
    ) -> None:
        get_stream_metrics().record_session_closed(provider_type, duration, *a, **kw)

    def record_session_failed(provider_type, *a, **kw) -> None:
        get_stream_metrics().record_session_failed(provider_type, *a, **kw)

    def record_stream_error(provider_type, error_type="unknown", *a, **kw) -> None:
        get_stream_metrics().record_stream_error(provider_type, error_type, *a, **kw)

    def update_stream_session_state(provider_type: str, state: str, *a, **kw) -> None:
        get_stream_metrics().update_stream_session_state(provider_type, state, *a, **kw)

    def update_stream_session_state_sync(
        provider_type: str, state: str, *a, **kw
    ) -> None:
        get_stream_metrics().update_stream_session_state_sync(
            provider_type, state, *a, **kw
        )

    def reset_stream_metrics_for_tests() -> None:
        """Reset all metric collectors for test isolation."""
        global _metrics
        if _metrics is not None:
            _metrics.reset()
        _metrics = None

except ImportError:

    class StreamMetrics:
        """No-op fallback when prometheus_client is not installed."""

        def record_frame_received(self, *a, **kw) -> None:
            pass

        def record_frame_dropped(self, *a, **kw) -> None:
            pass

        def update_buffer_bytes(self, *a, **kw) -> None:
            pass

        def record_consumer_lag(self, *a, **kw) -> None:
            pass

        def clear_buffer_bytes(self, *a, **kw) -> None:
            pass

        def observe_frame_latency(self, *a, **kw) -> None:
            pass

        def record_session_created(self, *a, **kw) -> None:
            pass

        def record_session_closed(self, *a, **kw) -> None:
            pass

        def record_session_failed(self, *a, **kw) -> None:
            pass

        def record_stream_error(self, *a, **kw) -> None:
            pass

        def update_stream_session_state(self, *a, **kw) -> None:
            pass

        def update_stream_session_state_sync(self, *a, **kw) -> None:
            pass

        def reset(self) -> None:
            pass

    def get_stream_metrics() -> StreamMetrics:
        return StreamMetrics()

    def record_frame_received(*a, **kw) -> None:
        pass

    def record_frame_dropped(*a, **kw) -> None:
        pass

    def update_buffer_bytes(*a, **kw) -> None:
        pass

    def record_consumer_lag(*a, **kw) -> None:
        pass

    def clear_buffer_bytes(*a, **kw) -> None:
        pass

    def observe_frame_latency(*a, **kw) -> None:
        pass

    def record_session_created(*a, **kw) -> None:
        pass

    def record_session_closed(*a, **kw) -> None:
        pass

    def record_session_failed(*a, **kw) -> None:
        pass

    def record_stream_error(*a, **kw) -> None:
        pass

    def update_stream_session_state(*a, **kw) -> None:
        pass

    def update_stream_session_state_sync(*a, **kw) -> None:
        pass

    def reset_stream_metrics_for_tests() -> None:
        pass
