from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Baseline:
    """Gaussian baseline for a metric at a specific camera/hour/dow."""

    camera_id: str
    hour: int  # 0-23
    dow: int  # 0=Monday, 6=Sunday
    metric: str  # e.g. "people_count", "vehicle_count"
    mean: float = 0.0
    std: float = 1.0
    n_samples: int = 0
    last_updated: str = ""


@dataclass
class DwellRecord:
    """Entity dwell time tracking."""

    entity_key: str  # e.g. "black sedan", "person in blue jacket"
    camera_id: str
    entry_time: str  # ISO timestamp
    exit_time: str = ""  # filled when entity leaves
    dwell_seconds: float = 0.0
    is_active: bool = True


@dataclass
class PatternRecord:
    """Discovered recurring pattern."""

    camera_id: str
    description: str  # "delivery vehicle arrives weekdays 15:30±15min"
    entity_type: str  # "vehicle", "person"
    time_window: str  # "15:15-15:45"
    support: float  # fraction of days this occurs (0-1)
    confidence: float  # statistical confidence
    occurrences: int  # total times seen
    last_seen: str = ""


@dataclass
class SynthesizedInsight:
    """Multi-signal insight — the "wow" output."""

    camera_id: str
    insight_type: str  # "anomaly", "pattern", "dwell", "trend", "security"
    severity: str  # "info", "medium", "high", "critical"
    confidence: float  # 0-1
    narrative: str  # natural language description
    signals: list = field(default_factory=list)  # contributing signals
    actionable: str = ""  # recommended action
    timestamp: str = ""
    dismissed: bool = False
