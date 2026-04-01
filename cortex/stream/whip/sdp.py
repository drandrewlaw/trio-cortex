from __future__ import annotations

import asyncio
import importlib
import time

from cortex.stream.config import StreamSettings

_ICE_GATHERING_TIMEOUT_SECONDS = 3.0


def _import_aiortc():
    try:
        module = importlib.import_module("aiortc")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "aiortc is required for WHIP support; install dependencies from requirements.txt"
        ) from exc
    return module


def _build_rtc_configuration():
    aiortc = _import_aiortc()
    ice_servers = []
    stun_server = StreamSettings().webrtc_stun_server
    if stun_server:
        ice_servers.append(aiortc.RTCIceServer(urls=stun_server))
    return aiortc.RTCConfiguration(iceServers=ice_servers or None)


def _offer_supports_h264(sdp_offer: str) -> bool:
    return "H264/90000" in sdp_offer.upper()


def _offer_has_media(sdp_offer: str, media_kind: str) -> bool:
    marker = f"m={media_kind} "
    return any(line.startswith(marker) for line in sdp_offer.splitlines())


def _offer_direction_is_valid(sdp_offer: str) -> bool:
    for line in sdp_offer.splitlines():
        stripped = line.strip()
        if stripped in ("a=recvonly", "a=inactive"):
            return False
    return True


def _add_preferred_transceivers(pc, sdp_offer: str) -> None:
    aiortc = _import_aiortc()
    h264_codecs = [
        codec
        for codec in aiortc.RTCRtpReceiver.getCapabilities("video").codecs
        if codec.mimeType.lower() == "video/h264"
    ]
    if not h264_codecs:
        raise RuntimeError("aiortc does not expose H.264 receive capabilities")

    if _offer_has_media(sdp_offer, "audio"):
        pc.addTransceiver("audio", direction="recvonly")

    if _offer_has_media(sdp_offer, "video"):
        video_transceiver = pc.addTransceiver("video", direction="recvonly")
        video_transceiver.setCodecPreferences(h264_codecs)


async def _wait_for_ice_gathering_complete(pc) -> None:
    deadline = time.monotonic() + _ICE_GATHERING_TIMEOUT_SECONDS
    while pc.iceGatheringState != "complete" and time.monotonic() < deadline:
        await asyncio.sleep(0.05)


__all__ = [
    "_build_rtc_configuration",
    "_add_preferred_transceivers",
    "_offer_direction_is_valid",
    "_offer_has_media",
    "_offer_supports_h264",
    "_wait_for_ice_gathering_complete",
]
