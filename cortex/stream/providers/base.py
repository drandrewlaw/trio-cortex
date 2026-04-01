from __future__ import annotations

from abc import ABC, abstractmethod


class StreamProvider(ABC):
    """Abstract base for stream source providers."""

    @abstractmethod
    async def start(self) -> None:
        """Begin ingesting and push frames to the associated MediaBuffer."""

    @abstractmethod
    async def stop(self) -> None:
        """Stop ingesting and release resources."""

    @abstractmethod
    def is_connected(self) -> bool:
        """Return True when the provider is actively producing frames."""
