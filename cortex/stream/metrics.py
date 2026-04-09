"""Stream metrics — optional Prometheus integration.

If prometheus_client is not installed, all metrics are no-ops.
All functions accept *args/*kwargs to tolerate caller signature variations.
"""

try:
    from prometheus_client import Counter, Gauge, Histogram, REGISTRY

    frames_received = None
    frames_dropped = None
    buffer_bytes = None
    consumer_lag_frames = None
    frame_latency = None
    sessions_total = None
    sessions_active = None
    session_duration = None
    stream_errors = None
    session_state_gauge = None

    def _normalize_label(value) -> str:
        if hasattr(value, "value"):
            return str(value.value)
        return str(value)

    def _init_metrics() -> None:
        global frames_received
        global frames_dropped
        global buffer_bytes
        global consumer_lag_frames
        global frame_latency
        global sessions_total
        global sessions_active
        global session_duration
        global stream_errors
        global session_state_gauge

        frames_received = Counter(
            "cortex_stream_frames_received",
            "Frames received",
            ["provider_type"],
        )
        frames_dropped = Counter(
            "cortex_stream_frames_dropped",
            "Frames dropped",
            ["provider_type"],
        )
        buffer_bytes = Gauge(
            "cortex_stream_buffer_bytes",
            "Buffer size bytes",
            ["session_id"],
        )
        consumer_lag_frames = Gauge(
            "cortex_stream_consumer_lag_frames",
            "Frames a consumer missed between get_frame calls",
            ["session_id"],
        )
        frame_latency = Histogram(
            "cortex_stream_frame_latency_seconds",
            "Frame processing latency",
            ["provider_type"],
        )
        sessions_total = Counter(
            "cortex_stream_sessions_total",
            "Stream sessions by outcome",
            ["provider_type", "outcome"],
        )
        sessions_active = Gauge(
            "cortex_stream_sessions_active",
            "Active stream sessions",
            ["provider_type"],
        )
        session_duration = Histogram(
            "cortex_stream_session_duration_seconds",
            "Stream session durations",
            ["provider_type"],
        )
        stream_errors = Counter(
            "cortex_stream_errors_total",
            "Stream errors",
            ["provider_type", "error_type"],
        )
        session_state_gauge = Gauge(
            "cortex_stream_session_state",
            "Session state",
            ["provider_type", "state"],
        )

    _init_metrics()

    def record_frame_received(provider_type: str, *a, **kw):
        frames_received.labels(provider_type=_normalize_label(provider_type)).inc()

    def record_frame_dropped(provider_type: str, *a, **kw):
        frames_dropped.labels(provider_type=_normalize_label(provider_type)).inc()

    def update_buffer_bytes(session_id: str, nbytes: int, *a, **kw):
        buffer_bytes.labels(session_id=str(session_id)).set(nbytes)

    def record_consumer_lag(session_id: str, lag_frames: int, *a, **kw):
        consumer_lag_frames.labels(session_id=str(session_id)).set(lag_frames)

    def clear_buffer_bytes(session_id: str, *a, **kw):
        buffer_bytes.labels(session_id=str(session_id)).set(0)

    def observe_frame_latency(provider_type: str, seconds: float, *a, **kw):
        frame_latency.labels(provider_type=_normalize_label(provider_type)).observe(
            seconds
        )

    def record_session_created(provider_type, *a, **kw):
        provider_label = _normalize_label(provider_type)
        sessions_total.labels(provider_type=provider_label, outcome="success").inc()
        sessions_active.labels(provider_type=provider_label).inc()

    def record_session_closed(provider_type, duration: float | None = None, *a, **kw):
        provider_label = _normalize_label(provider_type)
        sessions_active.labels(provider_type=provider_label).dec()
        if duration is not None:
            session_duration.labels(provider_type=provider_label).observe(duration)

    def record_session_failed(provider_type, *a, **kw):
        provider_label = _normalize_label(provider_type)
        sessions_total.labels(provider_type=provider_label, outcome="failed").inc()
        stream_errors.labels(
            provider_type=provider_label, error_type="session_failed"
        ).inc()

    def record_stream_error(provider_type, error_type="unknown", *a, **kw):
        stream_errors.labels(
            provider_type=_normalize_label(provider_type),
            error_type=str(error_type),
        ).inc()

    def update_stream_session_state(provider_type: str, state: str, *a, **kw):
        session_state_gauge.labels(
            provider_type=_normalize_label(provider_type),
            state=str(state),
        ).set(1)

    def update_stream_session_state_sync(provider_type: str, state: str, *a, **kw):
        update_stream_session_state(provider_type, state)

    def reset_stream_metrics_for_tests() -> None:
        """Reset all metric collectors for test isolation."""
        seen_collectors = set()
        for collector_name, collector in list(REGISTRY._names_to_collectors.items()):
            if not collector_name.startswith(("cortex_stream_", "trio_stream_")):
                continue
            if collector in seen_collectors:
                continue
            seen_collectors.add(collector)
            try:
                REGISTRY.unregister(collector)
            except Exception:
                pass
        _init_metrics()

except ImportError:

    def record_frame_received(*a, **kw):
        pass

    def record_frame_dropped(*a, **kw):
        pass

    def update_buffer_bytes(*a, **kw):
        pass

    def record_consumer_lag(*a, **kw):
        pass

    def clear_buffer_bytes(*a, **kw):
        pass

    def observe_frame_latency(*a, **kw):
        pass

    def record_session_created(*a, **kw):
        pass

    def record_session_closed(*a, **kw):
        pass

    def record_session_failed(*a, **kw):
        pass

    def record_stream_error(*a, **kw):
        pass

    def update_stream_session_state(*a, **kw):
        pass

    def update_stream_session_state_sync(*a, **kw):
        pass

    def reset_stream_metrics_for_tests():
        pass
