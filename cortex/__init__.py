"""Trio Cortex — scene understanding with agent memory."""

import importlib

from cortex.stream.types import ProviderType, SessionState
from cortex.orchestrator import StreamOrchestrator

__all__ = [
    "ProviderType",
    "SessionState",
    "StreamOrchestrator",
]


def __getattr__(name: str):
    if name in ("InferenceRuntime", "RuntimeStatus", "get_inference_runtime"):
        m = importlib.import_module("cortex.inference")
        return getattr(m, name)
    if name == "SynthesisEngine":
        from cortex.synthesis import SynthesisEngine

        return SynthesisEngine
    if name == "InsightExtractor":
        from cortex.insights import InsightExtractor

        return InsightExtractor
    if name == "AgentMemory":
        from cortex.memory import AgentMemory

        return AgentMemory
    if name == "EntityTracker":
        from cortex.tracking import EntityTracker

        return EntityTracker
    if name == "TrioDB":
        from cortex.db import TrioDB

        return TrioDB
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
