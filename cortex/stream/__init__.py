"""Stream module — multi-source video ingestion.

Active providers:
  - RTSP (IP cameras)
  - FFmpeg HTTP/HLS (EarthCam, web streams)
  - YouTube Live
  - HTTP MPEG-TS upload

Legacy-only modules:
  - WHIP/WebRTC

Backward compat: `from cortex.stream import ContinuousStreamProcessor` still works.
"""

from cortex.stream.config import StreamSettings
from cortex.stream.exceptions import StreamError
from cortex.stream.manager import StreamManager
from cortex.stream.session import StreamSession
from cortex.stream.types import FrameSource, ProviderType, SessionState

# Backward compat — pipeline_unified.py imports this
from cortex.stream.continuous import ContinuousStreamProcessor

__all__ = [
    "ContinuousStreamProcessor",
    "FrameSource",
    "ProviderType",
    "SessionState",
    "StreamSession",
    "StreamManager",
    "StreamSettings",
    "StreamError",
]
