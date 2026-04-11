"""Stream module — multi-source video ingestion.

Active providers:
  - RTSP (IP cameras)
  - FFmpeg HTTP/HLS (EarthCam, web streams)
  - YouTube Live
  - HTTP MPEG-TS upload
"""

from cortex.stream.config import StreamSettings
from cortex.stream.exceptions import StreamError
from cortex.stream.manager import StreamManager
from cortex.stream.session import StreamSession
from cortex.stream.types import ProviderType, SessionState

__all__ = [
    "ProviderType",
    "SessionState",
    "StreamSession",
    "StreamManager",
    "StreamSettings",
    "StreamError",
]
