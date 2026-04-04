"""Intelligence Synthesis Engine — transforms raw events into actionable insights.

Architecture (multi-timescale):
  Real-time:  anomaly scoring per event (vs baseline)
  Hourly:     baseline update (μ/σ per camera/hour/dow)
  Daily:      pattern mining (FP-Growth on entity sequences)
  Daily:      LLM digest generation

Reference implementations:
  - Frigate NVR: event lifecycle model (enter/exit zones)
  - LinkedIn Luminol: time series anomaly detection (moving avg + ESD)
  - Ultralytics: dwell time = frame_count / fps
  - PyOD: outlier detection library
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger("trio.synthesis")


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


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
class Insight:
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


# ---------------------------------------------------------------------------
# Baseline Engine (Luminol-inspired)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Dwell Tracker (Ultralytics-inspired)
# ---------------------------------------------------------------------------


class DwellTracker:
    """Track entity dwell times based on semantic memory observations.

    Uses entity key (e.g. "black sedan") + camera_id to track
    when an entity enters and exits the scene.
    """

    def __init__(self):
        self._active: dict[tuple, DwellRecord] = {}  # (cam, entity_key) → DwellRecord
        self._completed: list[DwellRecord] = []

    def observe(self, camera_id: str, entity_key: str, timestamp: str):
        """Entity seen in frame — update or create dwell record."""
        key = (camera_id, entity_key)
        if key not in self._active:
            self._active[key] = DwellRecord(
                entity_key=entity_key,
                camera_id=camera_id,
                entry_time=timestamp,
                is_active=True,
            )
        # Update last seen
        self._active[key].exit_time = timestamp

    def check_exits(
        self,
        camera_id: str,
        current_entities: set[str],
        timestamp: str,
        timeout_seconds: float = 300,
    ):
        """Check which entities have left (not seen for timeout_seconds)."""
        exits = []
        for key, record in list(self._active.items()):
            if key[0] != camera_id:
                continue
            if key[1] not in current_entities:
                # Entity not in current frame — check if timed out
                try:
                    last_seen = datetime.fromisoformat(
                        record.exit_time or record.entry_time
                    )
                    now = datetime.fromisoformat(timestamp)
                    elapsed = (now - last_seen).total_seconds()
                    if elapsed > timeout_seconds:
                        record.is_active = False
                        entry = datetime.fromisoformat(record.entry_time)
                        record.dwell_seconds = (last_seen - entry).total_seconds()
                        self._completed.append(record)
                        if len(self._completed) > 1000:
                            self._completed = self._completed[-1000:]
                        exits.append(record)
                        del self._active[key]
                except Exception:
                    pass
        return exits

    def get_active_dwells(self, camera_id: str) -> list[DwellRecord]:
        """Get currently active dwell records for a camera."""
        now = datetime.now(timezone.utc)
        result = []
        for key, record in self._active.items():
            if key[0] != camera_id:
                continue
            try:
                entry = datetime.fromisoformat(record.entry_time)
                record.dwell_seconds = (now - entry).total_seconds()
            except Exception:
                pass
            result.append(record)
        return result

    def get_completed_dwells(
        self, camera_id: str | None = None, min_seconds: float = 0
    ) -> list[DwellRecord]:
        if camera_id:
            return [
                d
                for d in self._completed
                if d.camera_id == camera_id and d.dwell_seconds >= min_seconds
            ]
        return [d for d in self._completed if d.dwell_seconds >= min_seconds]


# ---------------------------------------------------------------------------
# Pattern Miner (FP-Growth inspired, simplified)
# ---------------------------------------------------------------------------


class PatternMiner:
    """Discover recurring patterns in entity appearance sequences.

    Simplified FP-Growth: discretize events into (entity_type, hour_bucket, dow)
    and count co-occurrences across days.
    """

    def mine_patterns(
        self,
        episodes: list[dict],
        camera_id: str,
        min_support: float = 0.15,
        min_occurrences: int = 3,
    ) -> list[PatternRecord]:
        """Mine temporal patterns from episodic memory."""
        # Filter to this camera
        cam_episodes = [e for e in episodes if e.get("camera_id") == camera_id]
        if len(cam_episodes) < 5:
            return []

        # Group by (entity_key, hour_bucket, day_of_week)
        pattern_counts: dict[str, dict] = defaultdict(
            lambda: {"days": set(), "times": [], "count": 0, "entity_type": ""}
        )

        for ep in cam_episodes:
            ts = ep.get("timestamp", "")
            try:
                dt = datetime.fromisoformat(ts)
            except Exception:
                continue

            # Extract entities from the episode
            desc = ep.get("description", "").lower()
            change_type = ep.get("change_type", "")
            severity = ep.get("severity", "info")

            # Use change_type as pattern key
            if change_type in ("vehicle_arrived", "person_appeared"):
                hour = dt.hour
                dow = dt.weekday()
                day_key = dt.strftime("%Y-%m-%d")

                pattern_key = f"{change_type}@{hour:02d}:00"
                p = pattern_counts[pattern_key]
                p["days"].add(day_key)
                p["times"].append(hour * 60 + dt.minute)
                p["count"] += 1
                p["entity_type"] = "vehicle" if "vehicle" in change_type else "person"

        # Filter by support
        total_days = len(
            set(
                datetime.fromisoformat(e["timestamp"]).strftime("%Y-%m-%d")
                for e in cam_episodes
                if "timestamp" in e
            )
        )
        if total_days == 0:
            return []

        patterns = []
        for key, data in pattern_counts.items():
            support = len(data["days"]) / max(total_days, 1)
            if support >= min_support and data["count"] >= min_occurrences:
                # Compute time window (mean ± std of minutes)
                times = data["times"]
                if times:
                    avg_min = sum(times) / len(times)
                    std_min = (
                        sum((t - avg_min) ** 2 for t in times) / len(times)
                    ) ** 0.5
                    h1, m1 = divmod(int(avg_min - std_min), 60)
                    h2, m2 = divmod(int(avg_min + std_min), 60)
                    time_window = f"{h1:02d}:{m1:02d}-{h2:02d}:{m2:02d}"
                else:
                    time_window = ""

                patterns.append(
                    PatternRecord(
                        camera_id=camera_id,
                        description=f"{key.replace('@', ' at ')} (seen {data['count']}x over {len(data['days'])} days)",
                        entity_type=data["entity_type"],
                        time_window=time_window,
                        support=round(support, 2),
                        confidence=round(min(1.0, support * 1.5), 2),
                        occurrences=data["count"],
                        last_seen=max(data["days"]) if data["days"] else "",
                    )
                )

        return sorted(patterns, key=lambda p: p.support * p.occurrences, reverse=True)


# ---------------------------------------------------------------------------
# Insight Generator (multi-signal → wow moment)
# ---------------------------------------------------------------------------


class InsightGenerator:
    """Combines baseline + dwell + patterns → actionable insights."""

    def generate_anomaly_insight(
        self,
        camera_id: str,
        metric: str,
        value: float,
        z_score: float,
        baseline: Baseline | None,
        timestamp: datetime,
    ) -> Insight | None:
        """Generate insight from anomaly score."""
        if abs(z_score) < 2.5:
            return None  # within normal range (2.5σ = ~1.2% chance)

        direction = "above" if z_score > 0 else "below"
        severity = "high" if abs(z_score) > 3.0 else "medium"
        pct = abs(round((value - baseline.mean) / max(baseline.mean, 1) * 100))

        # Natural language narrative (not z-scores)
        metric_name = metric.replace("_", " ").lower()
        hour = timestamp.hour
        dow_name = [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        ][timestamp.weekday()]

        if z_score > 0:
            if pct > 100:
                tone = f"unusually high — {value:.0f} {metric_name} vs the typical {baseline.mean:.0f} at this hour"
            else:
                tone = f"{pct}% higher than usual ({value:.0f} vs typical {baseline.mean:.0f})"
        else:
            if pct > 50:
                tone = f"unusually low — only {value:.0f} {metric_name} vs the typical {baseline.mean:.0f} at this hour"
            else:
                tone = f"{pct}% lower than usual ({value:.0f} vs typical {baseline.mean:.0f})"

        narrative = (
            f"{metric_name.title()} is {tone}. "
            f"This is a significant deviation for {dow_name} around {hour}:00 "
            f"(based on {baseline.n_samples} observations)."
        )

        return Insight(
            camera_id=camera_id,
            insight_type="anomaly",
            severity=severity,
            confidence=min(1.0, abs(z_score) / 5.0),
            narrative=narrative,
            signals=[
                {"type": "z_score", "value": round(z_score, 2)},
                {"type": "baseline", "mean": baseline.mean, "std": baseline.std},
                {"type": "observation", "value": value},
            ],
            actionable="Investigate" if severity == "high" else "Monitor",
            timestamp=timestamp.isoformat(),
        )

    def generate_dwell_insight(
        self, dwell: DwellRecord, avg_dwell: float, std_dwell: float
    ) -> Insight | None:
        """Generate insight from unusual dwell time."""
        if std_dwell < 1:
            return None
        z = (dwell.dwell_seconds - avg_dwell) / max(std_dwell, 1)
        if z < 2.0:
            return None

        hours = dwell.dwell_seconds / 3600
        avg_hours = avg_dwell / 3600
        severity = "high" if z > 3.0 else "medium"

        narrative = (
            f"{dwell.entity_key} has been present for {hours:.1f}h "
            f"(avg for this type: {avg_hours:.1f}h). "
            f"Dwell time is {z:.1f}σ above normal."
        )

        return Insight(
            camera_id=dwell.camera_id,
            insight_type="dwell",
            severity=severity,
            confidence=min(1.0, z / 5.0),
            narrative=narrative,
            signals=[
                {"type": "dwell", "seconds": dwell.dwell_seconds},
                {"type": "baseline_dwell", "avg": avg_dwell, "std": std_dwell},
            ],
            actionable="Investigate prolonged presence"
            if severity == "high"
            else "Monitor",
            timestamp=dwell.entry_time,
        )

    def generate_vehicle_frequency_insight(
        self,
        camera_id: str,
        entity_key: str,
        appearances: list[dict],
        quiet_hours: tuple[int, int] = (22, 6),
    ) -> Insight | None:
        """Generate insight for vehicle appearing frequently during unusual hours."""
        quiet_start, quiet_end = quiet_hours
        night_appearances = []
        for a in appearances:
            try:
                dt = datetime.fromisoformat(a.get("last_seen", a.get("timestamp", "")))
                h = dt.hour
                if h >= quiet_start or h < quiet_end:
                    night_appearances.append(a)
            except Exception:
                continue

        if len(night_appearances) < 2:
            return None

        # Check if this is a new (non-regular) entity
        is_regular = any(a.get("is_regular", False) for a in appearances)
        times_seen = len(appearances)

        severity = (
            "high" if len(night_appearances) >= 3 and not is_regular else "medium"
        )

        narrative = (
            f"{entity_key.title()} appeared {len(night_appearances)}x during quiet hours "
            f"({quiet_start}:00-{quiet_end}:00) in the observation period. "
            f"Total sightings: {times_seen}x. "
            f"{'NOT a regular vehicle — first seen recently.' if not is_regular else 'Known regular vehicle.'}"
        )

        return Insight(
            camera_id=camera_id,
            insight_type="security",
            severity=severity,
            confidence=0.8 if not is_regular else 0.4,
            narrative=narrative,
            signals=[
                {
                    "type": "frequency",
                    "total": times_seen,
                    "night": len(night_appearances),
                },
                {"type": "regularity", "is_regular": is_regular},
            ],
            actionable="Recommend investigation"
            if severity == "high"
            else "Continue monitoring",
            timestamp=datetime.now(timezone.utc).isoformat(),
        )


# ---------------------------------------------------------------------------
# Synthesis Engine (orchestrator)
# ---------------------------------------------------------------------------


class SynthesisEngine:
    """Main orchestrator — runs all synthesis layers.

    Usage:
        engine = SynthesisEngine(db_path)
        engine.load()

        # Real-time: on each new event
        insights = engine.process_event(camera_id, event)

        # Hourly: update baselines
        engine.update_baselines_from_db()

        # Daily: mine patterns + generate digest
        patterns = engine.mine_patterns(camera_id)
        digest = engine.generate_daily_digest(camera_id)
    """

    def __init__(self, db_path: str, memory_store_dir: str):
        self.db_path = db_path
        self.memory_dir = memory_store_dir
        self.baseline_engine = BaselineEngine(db_path)
        self.dwell_tracker = DwellTracker()
        self.pattern_miner = PatternMiner()
        self.insight_gen = InsightGenerator()

    def load(self):
        self.baseline_engine.load()
        logger.info("Synthesis engine ready")

    def save(self):
        self.baseline_engine.save()

    def process_event(
        self,
        camera_id: str,
        people_count: int,
        vehicle_count: int,
        entities: dict,
        description: str,
        timestamp: str,
    ) -> list[Insight]:
        """Process a single event — real-time synthesis.

        Updates baselines, checks dwell, scores anomaly.
        Returns list of insights (may be empty if event is normal).
        """
        insights = []

        try:
            dt = datetime.fromisoformat(timestamp)
        except Exception:
            dt = datetime.now(timezone.utc)

        # 1. Update baselines
        self.baseline_engine.update(camera_id, "people_count", people_count, dt)
        self.baseline_engine.update(camera_id, "vehicle_count", vehicle_count, dt)

        # 2. Score anomaly
        for metric, value in [
            ("people_count", people_count),
            ("vehicle_count", vehicle_count),
        ]:
            z = self.baseline_engine.score_anomaly(camera_id, metric, value, dt)
            baseline = self.baseline_engine.get_baseline(camera_id, metric, dt)
            if baseline:
                insight = self.insight_gen.generate_anomaly_insight(
                    camera_id, metric, value, z, baseline, dt
                )
                if insight:
                    insights.append(insight)

        # 3. Track dwell for vehicles
        vehicles = entities.get("vehicles", [])
        current_vehicle_keys = set()
        for v in vehicles:
            key = (
                f"{v.get('color', '')} {v.get('make', '')} {v.get('type', '')}".strip()
            )
            key = " ".join(key.split())  # normalize spaces
            if key and key != "unknown":
                current_vehicle_keys.add(key)
                self.dwell_tracker.observe(camera_id, key, timestamp)

        # Check for exits
        exits = self.dwell_tracker.check_exits(
            camera_id, current_vehicle_keys, timestamp
        )
        for exit_record in exits:
            if exit_record.dwell_seconds > 60:  # only track >1min
                insight = self.insight_gen.generate_dwell_insight(
                    exit_record, avg_dwell=1800, std_dwell=900
                )  # TODO: compute from history
                if insight:
                    insights.append(insight)

        # 4. Check vehicle night frequency (from semantic memory)
        semantic_path = Path(self.memory_dir) / "semantic.json"
        if semantic_path.exists():
            try:
                semantic = json.loads(semantic_path.read_text())
                cam_data = semantic.get(camera_id, {})
                quiet_hours = tuple(cam_data.get("quiet_hours", [22, 6]))
                for v in cam_data.get("known_vehicles", []):
                    if not v.get("is_regular", False) and v.get("times_seen", 0) >= 3:
                        insight = self.insight_gen.generate_vehicle_frequency_insight(
                            camera_id, v["key"], [v], quiet_hours
                        )
                        if insight:
                            insights.append(insight)
            except Exception:
                pass

        return insights

    def mine_patterns(self, camera_id: str) -> list[PatternRecord]:
        """Mine temporal patterns from episodic memory (run daily)."""
        episodic_path = Path(self.memory_dir) / "episodic.json"
        if not episodic_path.exists():
            return []
        try:
            episodes = json.loads(episodic_path.read_text())
            return self.pattern_miner.mine_patterns(episodes, camera_id)
        except Exception as e:
            logger.warning("Pattern mining failed: %s", e)
            return []

    def get_baselines_summary(self, camera_id: str) -> dict:
        """Get current baseline summary for a camera."""
        summary = {}
        for key, b in self.baseline_engine._baselines.items():
            if key[0] == camera_id:
                metric = key[3]
                if metric not in summary:
                    summary[metric] = {"hours": {}}
                summary[metric]["hours"][
                    f"{b.hour:02d}:00 {['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][b.dow]}"
                ] = {
                    "mean": round(b.mean, 1),
                    "std": round(b.std, 1),
                    "samples": b.n_samples,
                }
        return summary

    def generate_daily_digest(self, camera_id: str, date: str | None = None) -> dict:
        """Generate daily intelligence digest (run daily, uses LLM if available)."""
        # Gather data
        patterns = self.mine_patterns(camera_id)
        baselines = self.get_baselines_summary(camera_id)
        active_dwells = self.dwell_tracker.get_active_dwells(camera_id)
        completed_dwells = self.dwell_tracker.get_completed_dwells(camera_id)

        # Compute stats
        semantic_path = Path(self.memory_dir) / "semantic.json"
        cam_data = {}
        if semantic_path.exists():
            try:
                cam_data = json.loads(semantic_path.read_text()).get(camera_id, {})
            except Exception:
                pass

        digest = {
            "camera_id": camera_id,
            "date": date or datetime.now().strftime("%Y-%m-%d"),
            "summary": {
                "total_observations": cam_data.get("total_observations", 0),
                "known_vehicles": len(cam_data.get("known_vehicles", [])),
                "regular_vehicles": sum(
                    1 for v in cam_data.get("known_vehicles", []) if v.get("is_regular")
                ),
                "patterns_discovered": len(patterns),
                "active_dwells": len(active_dwells),
            },
            "patterns": [asdict(p) for p in patterns[:10]],
            "baselines": baselines,
            "active_dwells": [asdict(d) for d in active_dwells],
            "notable_dwells": [
                asdict(d) for d in completed_dwells if d.dwell_seconds > 3600
            ],
        }

        return digest
