from __future__ import annotations

from collections import defaultdict
from datetime import datetime

from cortex.synthesis.models import PatternRecord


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
