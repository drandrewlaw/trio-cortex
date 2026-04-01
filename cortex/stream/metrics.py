"""Stream metrics — optional Prometheus integration.

If prometheus_client is not installed, all metrics are no-ops.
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
    session_state_gauge = Gauge("trio_stream_session_state", "Session state", ["camera_id", "state"])

    def record_frame_received(camera_id: str):
        frames_received.labels(camera_id=camera_id).inc()

    def record_frame_dropped(camera_id: str):
        frames_dropped.labels(camera_id=camera_id).inc()

    def update_buffer_bytes(camera_id: str, nbytes: int):
        buffer_bytes.labels(camera_id=camera_id).set(nbytes)

    def clear_buffer_bytes(camera_id: str):
        buffer_bytes.labels(camera_id=camera_id).set(0)

    def observe_frame_latency(camera_id: str, seconds: float):
        frame_latency.labels(camera_id=camera_id).observe(seconds)

    def record_session_created():
        sessions_created.inc()

    def record_session_closed():
        sessions_closed.inc()

    def record_session_failed():
        sessions_failed.inc()

    def update_stream_session_state(camera_id: str, state: str):
        session_state_gauge.labels(camera_id=camera_id, state=state).set(1)

    def update_stream_session_state_sync(camera_id: str, state: str):
        update_stream_session_state(camera_id, state)

    stream_errors = Counter("trio_stream_errors", "Stream errors", ["camera_id"])

    def record_stream_error(camera_id: str):
        stream_errors.labels(camera_id=camera_id).inc()

except ImportError:
    def record_frame_received(camera_id: str): pass
    def record_frame_dropped(camera_id: str): pass
    def update_buffer_bytes(camera_id: str, nbytes: int): pass
    def clear_buffer_bytes(camera_id: str): pass
    def observe_frame_latency(camera_id: str, seconds: float): pass
    def record_session_created(): pass
    def record_session_closed(): pass
    def record_session_failed(): pass
    def update_stream_session_state(camera_id: str, state: str): pass
    def update_stream_session_state_sync(camera_id: str, state: str): pass
    def record_stream_error(camera_id: str): pass
