from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace


def load_sdp_module(monkeypatch):
    fake_aiortc = ModuleType("aiortc")

    class FakeCodec:
        def __init__(self, mime_type: str):
            self.mimeType = mime_type

    class FakeReceiver:
        @staticmethod
        def getCapabilities(kind: str):
            assert kind == "video"
            return SimpleNamespace(codecs=[FakeCodec("video/H264"), FakeCodec("video/VP8")])

    class FakeIceServer:
        def __init__(self, urls):
            self.urls = urls

    class FakeConfiguration:
        def __init__(self, iceServers=None):
            self.iceServers = iceServers

    fake_aiortc.RTCRtpReceiver = FakeReceiver
    fake_aiortc.RTCIceServer = FakeIceServer
    fake_aiortc.RTCConfiguration = FakeConfiguration
    monkeypatch.setitem(sys.modules, "aiortc", fake_aiortc)

    import cortex.stream.whip.sdp as sdp

    return importlib.reload(sdp)


def test_offer_supports_h264(monkeypatch) -> None:
    sdp = load_sdp_module(monkeypatch)
    offer = Path("tests/fixtures/test_sdp_offer.sdp").read_text()
    assert sdp._offer_supports_h264(offer) is True


def test_offer_supports_h264_false_for_vp8_only(monkeypatch) -> None:
    sdp = load_sdp_module(monkeypatch)
    offer = "m=video 9 UDP/TLS/RTP/SAVPF 96\na=rtpmap:96 VP8/90000"
    assert sdp._offer_supports_h264(offer) is False


def test_offer_direction_is_valid_for_sendrecv(monkeypatch) -> None:
    sdp = load_sdp_module(monkeypatch)
    offer = Path("tests/fixtures/test_sdp_offer.sdp").read_text()
    assert sdp._offer_direction_is_valid(offer) is True


def test_offer_direction_is_invalid_for_recvonly(monkeypatch) -> None:
    sdp = load_sdp_module(monkeypatch)
    offer = Path("tests/fixtures/test_sdp_offer.sdp").read_text().replace("a=sendrecv", "a=recvonly")
    assert sdp._offer_direction_is_valid(offer) is False


def test_add_preferred_transceivers_prefers_h264(monkeypatch) -> None:
    sdp = load_sdp_module(monkeypatch)
    offer = Path("tests/fixtures/test_sdp_offer.sdp").read_text()

    class FakeTransceiver:
        def __init__(self, kind: str, direction: str):
            self.kind = kind
            self.direction = direction
            self.codec_preferences = None

        def setCodecPreferences(self, codecs):
            self.codec_preferences = codecs

    class FakePeerConnection:
        def __init__(self):
            self.transceivers = []

        def addTransceiver(self, kind: str, direction: str):
            transceiver = FakeTransceiver(kind, direction)
            self.transceivers.append(transceiver)
            return transceiver

    pc = FakePeerConnection()
    sdp._add_preferred_transceivers(pc, offer)

    video = next(transceiver for transceiver in pc.transceivers if transceiver.kind == "video")
    assert video.direction == "recvonly"
    assert [codec.mimeType for codec in video.codec_preferences] == ["video/H264"]
