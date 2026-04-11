"""MPEG-TS keyframe detection utilities.

Moved from ``cortex.stream.providers.ffmpeg_http`` to decouple keyframe
heuristics from the HTTP ingest provider.
"""

from __future__ import annotations

_TS_PACKET_SIZE = 188
_TS_SYNC_BYTE = 0x47

_NAL_TYPE_SPS = 7
_NAL_TYPE_PPS = 8


def mpegts_contains_random_access(payload: bytes) -> bool:
    """Check TS-level random_access_indicator bit."""
    size = len(payload)
    if size < _TS_PACKET_SIZE:
        return False

    offset = 0
    while offset < size and payload[offset] != _TS_SYNC_BYTE:
        offset += 1

    while offset + _TS_PACKET_SIZE <= size:
        if payload[offset] != _TS_SYNC_BYTE:
            offset += 1
            while offset < size and payload[offset] != _TS_SYNC_BYTE:
                offset += 1
            continue

        adaptation_field_control = (payload[offset + 3] >> 4) & 0x03
        if adaptation_field_control in (2, 3):
            adaptation_length = payload[offset + 4]
            if adaptation_length > 0:
                flags = payload[offset + 5]
                if flags & 0x40:
                    return True

        offset += _TS_PACKET_SIZE

    return False


def extract_ts_payload_bytes(payload: bytes) -> bytes:
    """Extract elementary stream bytes from MPEG-TS packets."""
    size = len(payload)
    if size < _TS_PACKET_SIZE:
        return b""

    offset = 0
    while offset < size and payload[offset] != _TS_SYNC_BYTE:
        offset += 1

    parts = bytearray()
    while offset + _TS_PACKET_SIZE <= size:
        if payload[offset] != _TS_SYNC_BYTE:
            next_sync = payload.find(b"\x47", offset + 1)
            if next_sync == -1:
                break
            offset = next_sync
            continue

        afc = (payload[offset + 3] >> 4) & 0x03
        header_end = offset + 4
        if afc in (2, 3):
            adaptation_length = payload[offset + 4]
            header_end += 1 + adaptation_length
        if afc in (1, 3) and header_end < offset + _TS_PACKET_SIZE:
            parts.extend(payload[header_end : offset + _TS_PACKET_SIZE])

        offset += _TS_PACKET_SIZE

    return bytes(parts)


def annexb_has_sps_pps(payload: bytes) -> bool:
    """Return whether Annex-B byte stream contains both SPS and PPS NAL units."""
    if len(payload) < 4:
        return False
    found_sps = False
    found_pps = False
    idx = 0
    size = len(payload)
    while idx < size:
        start = payload.find(b"\x00\x00\x01", idx)
        if start == -1:
            break
        nal_start = start + 3
        if nal_start >= size:
            break
        nal_type = payload[nal_start] & 0x1F
        if nal_type == _NAL_TYPE_SPS:
            found_sps = True
        elif nal_type == _NAL_TYPE_PPS:
            found_pps = True
        if found_sps and found_pps:
            return True
        idx = nal_start + 1
    return False


def mpegts_contains_decodable_keyframe(payload: bytes) -> bool:
    """Return whether MPEG-TS contains a keyframe with SPS + PPS.

    Checks random_access_indicator first (fast reject), then verifies
    SPS+PPS NAL units are present so ffmpeg can actually decode.
    """
    if not mpegts_contains_random_access(payload):
        return False
    es_bytes = extract_ts_payload_bytes(payload)
    return annexb_has_sps_pps(es_bytes)
