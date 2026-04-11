"""cortex.tracking — entity identity tracking subpackage."""

from cortex.tracking.entity_tracker import EntityTracker
from cortex.tracking.matcher import extract_type, normalize_appearance_key
from cortex.tracking.types import TrackedEntity, _distance

__all__ = [
    "EntityTracker",
    "TrackedEntity",
    "normalize_appearance_key",
    "extract_type",
    "_distance",
]
