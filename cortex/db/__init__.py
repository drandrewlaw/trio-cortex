from cortex.db.base import TrioDBBase, _DEFAULT_DB, _pg_available, logger
from cortex.db.mixin_vjepa import VjepaMixin
from cortex.db.mixin_observations import ObservationsMixin
from cortex.db.mixin_scenes import ScenesMixin
from cortex.db.mixin_entities import EntitiesMixin
from cortex.db.mixin_state import StateMixin
from cortex.db.mixin_sessions import SessionsMixin
from cortex.db.mixin_alerts import AlertsMixin

__all__ = [
    "TrioDB",
    "TrioDBBase",
    "_DEFAULT_DB",
    "_pg_available",
    "logger",
]


class TrioDB(
    VjepaMixin,
    ObservationsMixin,
    ScenesMixin,
    EntitiesMixin,
    StateMixin,
    SessionsMixin,
    AlertsMixin,
    TrioDBBase,
):
    """Composite DB access — same interface as the monolithic TrioDB."""

    pass
