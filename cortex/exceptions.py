"""Typed exceptions for the cortex package."""

from __future__ import annotations


class CortexError(Exception):
    """Base exception for all cortex errors."""


class VLMError(CortexError):
    """VLM inference failed."""


class LLMError(CortexError):
    """LLM completion failed."""


class DatabaseError(CortexError):
    """Database operation failed."""


class EntityNotFoundError(DatabaseError):
    """Requested entity does not exist in the database."""


class ConfigError(CortexError):
    """Configuration is missing or invalid."""
