"""Stream metrics — optional Prometheus integration.

If prometheus_client is not installed, all metrics are no-ops.
All functions accept *args/*kwargs to tolerate caller signature variations.
"""

try:
    from prometheus_client import Counter, Gauge, Histogram

    frames_received = Counter("trio_stream_frames_received", "Frames received", ["camera_id"])
    frames_dropped = Counter("trio_stream_frames_dropped", "Frames dropped", ["camera_id"])
    buffer_bytes = Gauge("trio_stream_buffer_bytes", "Buffer size bytes", ["camera_id"])
    frame_latency = Histogram("trio_stream_frame_latency", "Frame processing latency", ["camera_id"])
    sessions_created = Counter("trio_stream_sessions_created", "Sessions created")
    sessions_closed = Counter("trio_stream_sessions_closed", "Sessions closed")
    sessions_failed = Counter("trio_stream_sessions_failed", "Sessions failed")
    stream_errors = Counter("trio_stream_errors", "Stream errors", ["camera_id"])
    session_state_gauge = Gauge("trio_stream_session_state", "Session state", ["camera_id", "state"])

    def record_frame_received(camera_id: str, *a, **kw):
        frames_received.labels(camera_id=camera_id).inc()

    def record_frame_dropped(camera_id: str, *a, **kw):
        frames_dropped.labels(camera_id=camera_id).inc()

    def update_buffer_bytes(camera_id: str, nbytes: int, *a, **kw):
        buffer_bytes.labels(camera_id=camera_id).set(nbytes)

    def clear_buffer_bytes(camera_id: str, *a, **kw):
        buffer_bytes.labels(camera_id=camera_id).set(0)

    def observe_frame_latency(camera_id: str, seconds: float, *a, **kw):
        frame_latency.labels(camera_id=camera_id).observe(seconds)

    def record_session_created(*a, **kw):
        sessions_created.inc()

    def record_session_closed(*a, **kw):
        sessions_closed.inc()

    def record_session_failed(*a, **kw):
        sessions_failed.inc()

    def record_stream_error(*a, **kw):
        camera_id = a[0] if a else "unknown"
        stream_errors.labels(camera_id=str(camera_id)).inc()

    def update_stream_session_state(camera_id: str, state: str, *a, **kw):
        session_state_gauge.labels(camera_id=camera_id, state=state).set(1)

    def update_stream_session_state_sync(camera_id: str, state: str, *a, **kw):
        update_stream_session_state(camera_id, state)

except ImportError:
    def record_frame_received(*a, **kw): pass
    def record_frame_dropped(*a, **kw): pass
    def update_buffer_bytes(*a, **kw): pass
    def clear_buffer_bytes(*a, **kw): pass
    def observe_frame_latency(*a, **kw): pass
    def record_session_created(*a, **kw): pass
    def record_session_closed(*a, **kw): pass
    def record_session_failed(*a, **kw): pass
    def record_stream_error(*a, **kw): pass
    def update_stream_session_state(*a, **kw): pass
    def update_stream_session_state_sync(*a, **kw): pass
