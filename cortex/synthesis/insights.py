from __future__ import annotations

from datetime import datetime, timezone

from cortex.synthesis.models import Baseline, DwellRecord, SynthesizedInsight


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
    ) -> SynthesizedInsight | None:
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

        return SynthesizedInsight(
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
    ) -> SynthesizedInsight | None:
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

        return SynthesizedInsight(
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
    ) -> SynthesizedInsight | None:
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

        return SynthesizedInsight(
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
