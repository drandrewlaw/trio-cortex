from __future__ import annotations

import logging
import math
from datetime import datetime, timezone

from cortex.synthesis.models import Baseline

logger = logging.getLogger("cortex.synthesis.baseline")

_baselines_table_ready = False


def _ensure_baselines_table() -> None:
    """Create baselines table if it does not exist (called once per process)."""
    global _baselines_table_ready
    if _baselines_table_ready:
        return
    from cortex.pg import db_conn

    with db_conn() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS baselines (
            camera_id TEXT, hour INT, dow INT, metric TEXT,
            mean REAL, std REAL, n_samples INT, last_updated TEXT,
            PRIMARY KEY (camera_id, hour, dow, metric))""")
    _baselines_table_ready = True


class BaselineEngine:
    """Computes and maintains Gaussian baselines per camera/hour/dow.

    Uses Welford's online algorithm for incremental mean/variance updates.
    No ML needed — just statistics.
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._baselines: dict[
            tuple, Baseline
        ] = {}  # (cam, hour, dow, metric) → Baseline

    def load(self):
        """Load baselines from PG."""
        from cortex.pg import db_conn

        try:
            _ensure_baselines_table()
            with db_conn() as db:
                for row in db.execute("SELECT * FROM baselines").fetchall():
                    key = (row[0], row[1], row[2], row[3])
                    self._baselines[key] = Baseline(
                        camera_id=row[0],
                        hour=row[1],
                        dow=row[2],
                        metric=row[3],
                        mean=row[4],
                        std=row[5],
                        n_samples=row[6],
                        last_updated=row[7],
                    )
            logger.info("Loaded %d baselines", len(self._baselines))
        except Exception as e:
            logger.warning("Failed to load baselines: %s", e)

    def save(self):
        """Persist baselines to PG."""
        from cortex.pg import db_conn

        try:
            _ensure_baselines_table()
            with db_conn() as db:
                for b in self._baselines.values():
                    db.execute(
                        """INSERT INTO baselines VALUES (?,?,?,?,?,?,?,?)
                           ON CONFLICT (camera_id, hour, dow, metric)
                           DO UPDATE SET mean=EXCLUDED.mean, std=EXCLUDED.std,
                                         n_samples=EXCLUDED.n_samples, last_updated=EXCLUDED.last_updated""",
                        (
                            b.camera_id,
                            b.hour,
                            b.dow,
                            b.metric,
                            b.mean,
                            b.std,
                            b.n_samples,
                            b.last_updated,
                        ),
                    )
        except Exception as e:
            logger.warning("Failed to save baselines: %s", e)

    def update(
        self,
        camera_id: str,
        metric: str,
        value: float,
        timestamp: datetime | None = None,
    ):
        """Update baseline with a new observation using Welford's algorithm."""
        ts = timestamp or datetime.now(timezone.utc)
        hour = ts.hour
        dow = ts.weekday()
        key = (camera_id, hour, dow, metric)

        if key not in self._baselines:
            self._baselines[key] = Baseline(
                camera_id=camera_id, hour=hour, dow=dow, metric=metric
            )

        b = self._baselines[key]
        b.n_samples += 1
        n = b.n_samples

        # Welford's online algorithm
        old_mean = b.mean
        b.mean += (value - old_mean) / n
        if n > 1:
            # Online variance: new_var = old_var + (value - old_mean)(value - new_mean) / n
            old_var = b.std**2
            new_var = old_var + ((value - old_mean) * (value - b.mean) - old_var) / n
            b.std = math.sqrt(max(0, new_var))
        b.last_updated = ts.isoformat()

    def get_baseline(
        self, camera_id: str, metric: str, timestamp: datetime | None = None
    ) -> Baseline | None:
        ts = timestamp or datetime.now(timezone.utc)
        key = (camera_id, ts.hour, ts.weekday(), metric)
        return self._baselines.get(key)

    def score_anomaly(
        self,
        camera_id: str,
        metric: str,
        value: float,
        timestamp: datetime | None = None,
    ) -> float:
        """Return z-score: how many standard deviations from baseline.

        Returns 0 if no baseline exists yet.
        Positive = above baseline, negative = below.
        """
        b = self.get_baseline(camera_id, metric, timestamp)
        if b is None or b.n_samples < 15:
            return 0.0  # need at least 15 samples for reliable z-score
        # Use max(std, 1.0) to avoid absurd z-scores when variance is tiny
        # (e.g. mean=0.1, std=0.05, value=1 → z=18 is misleading)
        effective_std = max(b.std, 1.0)
        return (value - b.mean) / effective_std
