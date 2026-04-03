class StreamError(Exception):
    """Base for all stream errors."""


class InvalidStateTransition(StreamError):
    """Raised when a session state transition is not valid."""


class SessionNotFound(StreamError):
    """Raised when a session_id doesn't exist in the manager."""


class MaxSessionsReached(StreamError):
    """Raised when max concurrent sessions limit is hit."""


class CameraIngestConflict(StreamError):
    """Raised when a camera already has an active inbound ingest."""


class WHIPNegotiationError(StreamError):
    """WHIP SDP negotiation failed."""


class StreamResolutionError(StreamError):
    """Failed to resolve a stream URL."""


class FrameCaptureError(StreamError):
    """Failed to capture a frame or clip from the media buffer."""


class ProviderTimeoutError(StreamError):
    """Provider did not connect within timeout."""
