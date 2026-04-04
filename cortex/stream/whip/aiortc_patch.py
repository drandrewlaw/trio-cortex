"""Monkey-patch aiortc to forward compressed H.264 frames."""

from __future__ import annotations

import asyncio
import importlib
import logging
import queue
from typing import Any

logger = logging.getLogger(__name__)

_original_decoder_worker = None
_patched = False
_patch_logged = False


def _receiver_module():
    try:
        return importlib.import_module("aiortc.rtcrtpreceiver")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "aiortc is required for WHIP support; install dependencies from requirements.txt"
        ) from exc


def _patched_decoder_worker(
    loop: asyncio.AbstractEventLoop,
    input_q: queue.Queue[Any],
    output_q: asyncio.Queue[Any],
) -> None:
    global _patch_logged

    if not _patch_logged:
        logger.info(
            "[WebRTC] decoder_worker bypass active; forwarding compressed frames"
        )
        _patch_logged = True

    while True:
        task = input_q.get()
        if task is None:
            asyncio.run_coroutine_threadsafe(output_q.put(None), loop)
            break

        _codec, encoded_frame = task
        asyncio.run_coroutine_threadsafe(output_q.put(encoded_frame), loop)


def apply_decoder_bypass() -> None:
    global _original_decoder_worker, _patched

    if _patched:
        return

    receiver_mod = _receiver_module()
    _original_decoder_worker = receiver_mod.decoder_worker
    receiver_mod.decoder_worker = _patched_decoder_worker
    _patched = True
    logger.info("[WebRTC] Patched aiortc decoder_worker for H.264 bypass")


def restore_decoder() -> None:
    global _patched

    if not _patched:
        return

    receiver_mod = _receiver_module()
    receiver_mod.decoder_worker = _original_decoder_worker
    _patched = False
