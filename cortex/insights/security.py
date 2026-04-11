from __future__ import annotations

from cortex.insights.types import RawInsight


def security_insights(p: dict, events: list[dict]) -> list[RawInsight]:
    insights: list[RawInsight] = []
    sec = p["security"]

    suspicious = sec.get("suspicious", 0)
    unauthorized = sec.get("unauthorized", 0)
    badge_count = sec.get("badge", 0)
    patrol = sec.get("patrol", 0)
    alarm = sec.get("alarm", 0)
    after_hours = sec.get("after_hours", 0)

    if suspicious > 0:
        insights.append(
            RawInsight(
                insight_type="anomaly",
                text=f"{suspicious} suspicious activity event(s) detected — recommend reviewing footage and increasing patrol frequency during affected hours",
                evidence=[f"suspicious={suspicious}"],
                confidence=0.7,
            )
        )

    if unauthorized > 0:
        insights.append(
            RawInsight(
                insight_type="anomaly",
                text=f"{unauthorized} unauthorized access event(s) (tailgating, propped doors, expired badges, unescorted visitors) — immediate security review recommended",
                evidence=[f"unauthorized={unauthorized}"],
                confidence=0.9,
            )
        )

    if badge_count > 0 and p["person_events"] > 0:
        badge_rate = badge_count / p["person_events"] * 100
        if badge_rate < 80:
            insights.append(
                RawInsight(
                    insight_type="recommendation",
                    text=f"Badge compliance rate {badge_rate:.0f}% ({badge_count}/{p['person_events']} people) — below 80% target, recommend enforcing badge-visible policy",
                    evidence=[
                        f"badge={badge_count}",
                        f"people={p['person_events']}",
                    ],
                )
            )

    if alarm > 0:
        insights.append(
            RawInsight(
                insight_type="anomaly",
                text=f"{alarm} alarm/emergency event(s) detected (triggered alarms, unattended stations, blind spots) — investigate and address security gaps",
                evidence=[f"alarms={alarm}"],
                confidence=0.8,
            )
        )

    if patrol > 0:
        insights.append(
            RawInsight(
                insight_type="pattern",
                text=f"{patrol} patrol/escort event(s) recorded — indicates active security operations; verify patrol schedule adherence and coverage gaps",
                evidence=[f"patrols={patrol}"],
            )
        )

    if after_hours > 0:
        insights.append(
            RawInsight(
                insight_type="anomaly",
                text=f"{after_hours} after-hours access event(s) — review against authorized after-hours personnel list for compliance",
                evidence=[f"after_hours={after_hours}"],
                confidence=0.7,
            )
        )

    return insights
