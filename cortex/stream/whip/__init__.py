"""Legacy note:

WHIP/WebRTC was the earlier public ingest path. Trio now uses camera-scoped
HTTP MPEG-TS ingest for the active public upload interface because it works
with simple outbound HTTP transport and NAT-friendly edge deployment.

This module is retained only as legacy reference code and is not part of the active public ingest path.
"""

from cortex.stream.whip.aiortc_patch import apply_decoder_bypass
from cortex.stream.whip.lifecycle import (
    create_whip_session,
    delete_whip_session,
    shutdown_all_sessions,
    start_orphan_reaper,
)

__all__ = [
    "apply_decoder_bypass",
    "create_whip_session",
    "delete_whip_session",
    "shutdown_all_sessions",
    "start_orphan_reaper",
]
