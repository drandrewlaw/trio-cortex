from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from cortex.synthesis.baseline import BaselineEngine
from cortex.synthesis.dwell import DwellTracker
from cortex.synthesis.insights import InsightGenerator
from cortex.synthesis.models import SynthesizedInsight, PatternRecord
from cortex.synthesis.patterns import PatternMiner

logger = logging.getLogger("cortex.synthesis.engine")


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
    ) -> list[SynthesizedInsight]:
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
