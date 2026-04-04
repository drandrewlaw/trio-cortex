"""Mem0-style Autonomous Memory Agent — LLM decides what to remember.

After each observation, the agent decides:
  ADD    → new fact worth remembering
  UPDATE → existing fact needs revision
  DELETE → outdated fact should be forgotten
  NOOP   → nothing worth changing

Uses the VLM's own text capabilities (no extra model needed).
Runs as a lightweight post-processing step after each VLM inference.

Also performs cross-episode pattern detection:
  "Tesla leaves at 8:30am on weekdays" (from 5 episodes)
  "Mail carrier comes at ~11am Mon-Sat" (from 12 episodes)
  "Lunch traffic declining 3 weeks straight" (from trend analysis)
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone

logger = logging.getLogger("trio.memory_agent")


@dataclass
class MemoryAction:
    """A decision made by the memory agent."""

    action: str  # ADD, UPDATE, DELETE, NOOP
    target: str  # what entity/fact
    detail: str  # human-readable explanation
    confidence: float  # 0-1


@dataclass
class Pattern:
    """A detected cross-episode pattern."""

    pattern_type: str  # routine, trend, anomaly_pattern, correlation
    description: str  # human-readable
    evidence_count: int  # how many episodes support this
    confidence: float  # 0-1
    first_seen: str  # timestamp
    last_seen: str  # timestamp


class MemoryAgent:
    """Autonomous memory management — decides what to remember, update, forget."""

    def __init__(self, memory):
        """
        Args:
            memory: AgentMemory instance from memory.py
        """
        self.memory = memory
        self._patterns: list[Pattern] = []

    def process_observation(
        self,
        camera_id: str,
        camera_name: str,
        entities: dict,
        description: str,
        yolo: dict | None = None,
    ) -> list[MemoryAction]:
        """Process a new observation and decide memory actions.

        This is the Mem0-style ADD/UPDATE/DELETE/NOOP decision engine.
        Pure Python — no LLM call needed for basic CRUD.
        """
        actions = []
        now = datetime.now(timezone.utc)
        now_str = now.isoformat()
        baseline = self.memory.get_baseline(camera_id, camera_name)

        # ── Vehicle Memory Management ──
        current_vehicles = {}
        for v in entities.get("vehicles", []):
            key = _vehicle_key(v)
            if key:
                current_vehicles[key] = v

        for key, v in current_vehicles.items():
            existing = next(
                (kv for kv in baseline.known_vehicles if kv.key == key), None
            )

            if existing is None:
                # ADD: never seen this vehicle before
                actions.append(
                    MemoryAction(
                        action="ADD",
                        target=f"vehicle:{key}",
                        detail=f"New vehicle observed: {key}",
                        confidence=0.8,
                    )
                )
            elif existing.times_seen < 3:
                # UPDATE: seen before, still learning
                actions.append(
                    MemoryAction(
                        action="UPDATE",
                        target=f"vehicle:{key}",
                        detail=f"Vehicle seen again ({existing.times_seen + 1}x). {'Will become REGULAR after 3 sightings.' if existing.times_seen + 1 >= 3 else 'Still tracking.'}",
                        confidence=0.9,
                    )
                )
            else:
                # NOOP: regular vehicle, no action needed
                actions.append(
                    MemoryAction(
                        action="NOOP",
                        target=f"vehicle:{key}",
                        detail=f"Regular vehicle, no action needed (seen {existing.times_seen}x)",
                        confidence=1.0,
                    )
                )

        # ── Person Memory Management ──
        for p in entities.get("persons", []):
            pkey = _person_key(p)
            if not pkey:
                continue

            existing = next(
                (kp for kp in baseline.known_persons if kp.key == pkey), None
            )
            hour = now.hour
            is_quiet = hour >= baseline.quiet_hours[0] or hour < baseline.quiet_hours[1]

            if existing is None:
                severity = "HIGH" if is_quiet else "MEDIUM"
                actions.append(
                    MemoryAction(
                        action="ADD",
                        target=f"person:{pkey}",
                        detail=f"New person type observed: {pkey}"
                        + (" during quiet hours!" if is_quiet else ""),
                        confidence=0.85,
                    )
                )
            else:
                actions.append(
                    MemoryAction(
                        action="UPDATE",
                        target=f"person:{pkey}",
                        detail=f"Known person type ({existing.times_seen + 1}x)",
                        confidence=0.9,
                    )
                )

        # ── Stale Entity Cleanup ──
        # DELETE entities not seen in 7+ days
        for kv in baseline.known_vehicles:
            if kv.last_seen:
                try:
                    last = datetime.fromisoformat(kv.last_seen.replace("Z", "+00:00"))
                    if (now - last).days > 7 and not kv.is_regular:
                        actions.append(
                            MemoryAction(
                                action="DELETE",
                                target=f"vehicle:{kv.key}",
                                detail=f"Vehicle not seen in {(now - last).days} days, removing from tracking",
                                confidence=0.7,
                            )
                        )
                except Exception:
                    pass

        # ── Activity Pattern Detection ──
        action = entities.get("action", "")
        if action and action not in ("unknown", "none", "parked"):
            actions.append(
                MemoryAction(
                    action="ADD" if action not in baseline.typical_actions else "NOOP",
                    target=f"action:{action}",
                    detail=f"Activity '{action}' {'is new for this location' if action not in baseline.typical_actions else 'is typical'}",
                    confidence=0.8,
                )
            )

        # ── Now apply the actions to memory ──
        self.memory.update_baseline(camera_id, camera_name, entities)

        # Log meaningful actions only
        meaningful = [a for a in actions if a.action != "NOOP"]
        if meaningful:
            logger.info(
                "Memory agent: %d actions (%s)",
                len(meaningful),
                ", ".join(f"{a.action}:{a.target}" for a in meaningful),
            )

        return actions

    def detect_patterns(self, camera_id: str) -> list[Pattern]:
        """Analyze episodic memory for cross-episode patterns.

        This is the "emergent intelligence" layer — finds patterns
        that no single event reveals.
        """
        episodes = [e for e in self.memory.episodic if e.get("camera_id") == camera_id]
        if len(episodes) < 5:
            return []

        patterns = []
        now = datetime.now(timezone.utc)

        # ── Pattern 1: Time-of-day routines ──
        # Group events by hour and find recurring ones
        hour_events = defaultdict(list)
        for ep in episodes:
            try:
                ts = datetime.fromisoformat(ep["timestamp"].replace("Z", "+00:00"))
                hour_events[ts.hour].append(ep)
            except Exception:
                pass

        for hour, events in hour_events.items():
            if len(events) >= 3:
                # Check if same type of event happens at this hour
                types = Counter(e.get("change_type", "") for e in events)
                dominant_type, count = types.most_common(1)[0]
                if count >= 3:
                    patterns.append(
                        Pattern(
                            pattern_type="routine",
                            description=f"Recurring activity at {hour:02d}:00 — {dominant_type} ({count} occurrences)",
                            evidence_count=count,
                            confidence=min(0.95, 0.5 + count * 0.1),
                            first_seen=events[0].get("timestamp", ""),
                            last_seen=events[-1].get("timestamp", ""),
                        )
                    )

        # ── Pattern 2: Vehicle routines ──
        vehicle_times = defaultdict(list)
        for ep in episodes:
            detail = ep.get("change_detail", "")
            if "vehicle" in detail.lower():
                try:
                    ts = datetime.fromisoformat(ep["timestamp"].replace("Z", "+00:00"))
                    # Extract vehicle name from detail
                    vehicle_times[detail].append(ts)
                except Exception:
                    pass

        for detail, times in vehicle_times.items():
            if len(times) >= 3:
                # Check if times cluster around same hour
                hours = [t.hour for t in times]
                avg_hour = sum(hours) / len(hours)
                std_hour = (sum((h - avg_hour) ** 2 for h in hours) / len(hours)) ** 0.5
                if std_hour < 2:  # events within 2-hour window
                    patterns.append(
                        Pattern(
                            pattern_type="routine",
                            description=f"Regular vehicle pattern: {detail[:50]} — typically around {int(avg_hour):02d}:00 (±{std_hour:.0f}h)",
                            evidence_count=len(times),
                            confidence=min(0.9, 0.5 + len(times) * 0.1),
                            first_seen=times[0].isoformat(),
                            last_seen=times[-1].isoformat(),
                        )
                    )

        # ── Pattern 3: Trend detection (for finance scenario) ──
        # Group by day and detect trending
        daily_people = defaultdict(list)
        for ep in episodes:
            try:
                ts = datetime.fromisoformat(ep["timestamp"].replace("Z", "+00:00"))
                day = ts.date().isoformat()
                daily_people[day].append(ep.get("people_count", 0))
            except Exception:
                pass

        if len(daily_people) >= 5:
            sorted_days = sorted(daily_people.keys())
            daily_avgs = [
                sum(daily_people[d]) / len(daily_people[d]) for d in sorted_days
            ]

            # Check for consistent decline or increase
            if len(daily_avgs) >= 3:
                recent_3 = daily_avgs[-3:]
                if all(recent_3[i] > recent_3[i + 1] for i in range(len(recent_3) - 1)):
                    decline_pct = round(
                        (1 - recent_3[-1] / max(recent_3[0], 0.1)) * 100
                    )
                    patterns.append(
                        Pattern(
                            pattern_type="trend",
                            description=f"Traffic declining for 3 consecutive periods (-{decline_pct}%)",
                            evidence_count=3,
                            confidence=0.75,
                            first_seen=sorted_days[-3],
                            last_seen=sorted_days[-1],
                        )
                    )
                elif all(
                    recent_3[i] < recent_3[i + 1] for i in range(len(recent_3) - 1)
                ):
                    increase_pct = round(
                        (recent_3[-1] / max(recent_3[0], 0.1) - 1) * 100
                    )
                    patterns.append(
                        Pattern(
                            pattern_type="trend",
                            description=f"Traffic increasing for 3 consecutive periods (+{increase_pct}%)",
                            evidence_count=3,
                            confidence=0.75,
                            first_seen=sorted_days[-3],
                            last_seen=sorted_days[-1],
                        )
                    )

        # ── Pattern 4: Anomaly clustering ──
        high_severity = [
            e for e in episodes if e.get("severity") in ("high", "critical")
        ]
        if len(high_severity) >= 3:
            # Check if anomalies cluster in time
            try:
                times = [
                    datetime.fromisoformat(e["timestamp"].replace("Z", "+00:00"))
                    for e in high_severity
                ]
                time_diffs = [
                    (times[i + 1] - times[i]).total_seconds() / 3600
                    for i in range(len(times) - 1)
                ]
                if time_diffs and max(time_diffs) < 48:  # all within 48 hours
                    patterns.append(
                        Pattern(
                            pattern_type="anomaly_pattern",
                            description=f"{len(high_severity)} high-severity events clustered within {max(time_diffs):.0f} hours — possible coordinated activity",
                            evidence_count=len(high_severity),
                            confidence=0.7,
                            first_seen=high_severity[0].get("timestamp", ""),
                            last_seen=high_severity[-1].get("timestamp", ""),
                        )
                    )
            except Exception:
                pass

        self._patterns = patterns
        return patterns

    def generate_intelligence_brief(
        self, camera_id: str, scene_type: str = "home"
    ) -> str:
        """Generate a natural language intelligence brief from memory.

        Scene-aware: different language for home vs security vs finance.
        """
        baseline = self.memory.get_baseline(camera_id)
        episodes = [e for e in self.memory.episodic if e.get("camera_id") == camera_id]
        patterns = self.detect_patterns(camera_id)

        brief_parts = []

        if scene_type == "home":
            # Home security brief
            brief_parts.append(f"**Your Home — Last {len(episodes)} Events**\n")

            regular_vehicles = [v for v in baseline.known_vehicles if v.is_regular]
            if regular_vehicles:
                brief_parts.append(
                    f"Recognized vehicles: {', '.join(v.key for v in regular_vehicles)}"
                )

            high_events = [
                e for e in episodes if e.get("severity") in ("high", "critical")
            ]
            if high_events:
                brief_parts.append(
                    f"\n⚠️ {len(high_events)} alert(s) requiring attention:"
                )
                for e in high_events[-5:]:
                    brief_parts.append(
                        f"  • {e['timestamp'][:16]} — {e.get('change_detail', '')}"
                    )

            if patterns:
                brief_parts.append("\n📊 Patterns detected:")
                for p in patterns[:5]:
                    brief_parts.append(f"  • {p.description}")

        elif scene_type == "security":
            brief_parts.append(
                f"**Security Posture — {baseline.total_observations} observations**\n"
            )

            # Badge compliance, access patterns
            high_events = [
                e for e in episodes if e.get("severity") in ("high", "critical")
            ]
            brief_parts.append(f"Incidents: {len(high_events)} high-severity events")

            if patterns:
                for p in patterns:
                    if p.pattern_type == "anomaly_pattern":
                        brief_parts.append(f"⚠️ PATTERN: {p.description}")

        elif scene_type in ("finance", "investment"):
            brief_parts.append(
                f"**Location Intelligence — {baseline.total_observations} data points**\n"
            )

            if patterns:
                for p in patterns:
                    if p.pattern_type == "trend":
                        brief_parts.append(f"📈 TREND: {p.description}")
                    elif p.pattern_type == "routine":
                        brief_parts.append(f"🕐 ROUTINE: {p.description}")

        return "\n".join(brief_parts)


def _vehicle_key(v: dict) -> str:
    vtype = v.get("type", "").lower().strip()
    color = v.get("color", "").lower().strip()
    brand = v.get("brand", v.get("make", "")).lower().strip()
    key = f"{color} {brand} {vtype}".strip()
    key = " ".join(key.split())  # collapse multiple spaces
    if not key or len(key) <= 2:
        return ""
    # Filter garbage entities from VLM hallucinations
    garbage = ("no vehicle", "unknown unknown", "not visible", "no visible", "unknown")
    if any(g == key for g in garbage) or not key.strip():
        return ""
    return key


def _person_key(p: dict) -> str:
    role = p.get("role", "").lower()
    attire = p.get("attire", p.get("appearance", "")).lower()
    action = p.get("action", "").lower()
    if not attire and not role and not action:
        return ""
    key = attire or role or action
    return key.strip()[:60]  # cap length for reasonable keys
