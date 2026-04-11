"""Insight data types."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RawInsight:
    """A single actionable insight extracted from event data."""

    insight_type: (
        str  # anomaly, trend, pattern, correlation, recommendation, comparison
    )
    text: str  # human-readable insight
    evidence: list[str] = field(default_factory=list)  # supporting data points
    hour: int | None = None  # relevant hour if time-specific
    confidence: float = 1.0
