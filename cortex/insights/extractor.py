"""Extract structured, actionable insights from event descriptions."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime

from cortex.insights.activity import (
    behavioral_insights,
    retail_insights,
    temporal_insights,
    traffic_insights,
)
from cortex.insights.demographics import demographic_insights
from cortex.insights.patterns import (
    ACTIVITY_PATTERNS,
    AGE_PATTERNS,
    ATTIRE_PATTERNS,
    DRINK_PATTERNS,
    GENDER_PATTERNS,
    SECURITY_PATTERNS,
    VEHICLE_PATTERNS,
)
from cortex.insights.security import security_insights
from cortex.insights.types import RawInsight
from cortex.insights.vehicles import vehicle_insights


class InsightExtractor:
    def extract(
        self, events: list[dict], scene_type: str | None = None
    ) -> list[RawInsight]:
        """Extract all insights from event descriptions.

        Args:
            events: list of event dicts with 'description' and 'timestamp'
            scene_type: optional scene hint ('retail', 'security', etc.)
                        prevents cross-contamination (e.g. badge insights on retail)
        """
        if not events:
            return []

        insights: list[RawInsight] = []

        parsed = self._parse_events(events)

        if scene_type is None:
            scene_type = self._detect_scene(parsed)

        insights.extend(traffic_insights(parsed, events))
        if scene_type != "security":
            insights.extend(demographic_insights(parsed, events))
        insights.extend(behavioral_insights(parsed, events, scene_type))
        if scene_type in ("security", "general"):
            insights.extend(security_insights(parsed, events))
        insights.extend(vehicle_insights(parsed, events))
        insights.extend(temporal_insights(parsed, events))
        if scene_type in ("retail", "restaurant", "general"):
            insights.extend(retail_insights(parsed, events))

        insights = self._deduplicate(insights)

        return insights

    def _parse_events(self, events: list[dict]) -> dict:
        data = {
            "activities": Counter(),
            "activity_by_hour": defaultdict(Counter),
            "gender": Counter(),
            "age": Counter(),
            "attire": Counter(),
            "vehicles": Counter(),
            "drinks": Counter(),
            "security": Counter(),
            "events_by_hour": Counter(),
            "person_events": 0,
            "vehicle_events": 0,
            "group_events": 0,
            "total": len(events),
        }

        for e in events:
            desc = e.get("description", "")
            hour = self._extract_hour(e.get("timestamp", ""))

            if hour is not None:
                data["events_by_hour"][hour] += 1

            for label, pat in ACTIVITY_PATTERNS.items():
                if pat.search(desc):
                    data["activities"][label] += 1
                    if hour is not None:
                        data["activity_by_hour"][hour][label] += 1

            is_person = False
            for label, pat in GENDER_PATTERNS.items():
                if pat.search(desc):
                    data["gender"][label] += 1
                    is_person = True
            for label, pat in AGE_PATTERNS.items():
                if pat.search(desc):
                    data["age"][label] += 1
                    is_person = True
            if is_person:
                data["person_events"] += 1

            for label, pat in ATTIRE_PATTERNS.items():
                if pat.search(desc):
                    data["attire"][label] += 1

            for label, pat in VEHICLE_PATTERNS.items():
                if pat.search(desc):
                    data["vehicles"][label] += 1
                    data["vehicle_events"] += 1

            for label, pat in DRINK_PATTERNS.items():
                if pat.search(desc):
                    data["drinks"][label] += 1

            for label, pat in SECURITY_PATTERNS.items():
                if pat.search(desc):
                    data["security"][label] += 1

            if ACTIVITY_PATTERNS["group"].search(desc):
                data["group_events"] += 1

        return data

    def _extract_hour(self, ts: str) -> int | None:
        try:
            return datetime.fromisoformat(ts.replace("Z", "+00:00")).hour
        except (ValueError, AttributeError):
            return None

    def _detect_scene(self, p: dict) -> str:
        sec = p["security"]
        drinks = p["drinks"]
        security_signals = (
            sec.get("badge", 0)
            + sec.get("patrol", 0)
            + sec.get("unauthorized", 0)
            + sec.get("alarm", 0)
        )
        retail_signals = (
            drinks.get("coffee", 0)
            + drinks.get("tall", 0)
            + drinks.get("grande", 0)
            + drinks.get("venti", 0)
            + p["activities"].get("ordering", 0)
        )

        if retail_signals > security_signals * 2:
            return "retail"
        if security_signals > retail_signals * 2:
            return "security"
        return "general"

    def _deduplicate(self, insights: list[RawInsight]) -> list[RawInsight]:
        if len(insights) <= 1:
            return insights

        unique = [insights[0]]
        for ins in insights[1:]:
            words = set(ins.text.lower().split())
            is_dup = False
            for existing in unique:
                existing_words = set(existing.text.lower().split())
                if words and existing_words:
                    overlap = len(words & existing_words) / len(words | existing_words)
                    if overlap > 0.6:
                        is_dup = True
                        break
            if not is_dup:
                unique.append(ins)

        return unique
