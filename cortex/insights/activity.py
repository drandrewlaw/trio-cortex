from __future__ import annotations

from cortex.insights.types import RawInsight


def traffic_insights(p: dict, events: list[dict]) -> list[RawInsight]:
    insights: list[RawInsight] = []
    total = p["total"]
    by_hour = p["events_by_hour"]

    if not by_hour:
        return insights

    peak_h = max(by_hour, key=by_hour.get)
    peak_count = by_hour[peak_h]
    avg_hourly = total / max(len(by_hour), 1)

    if peak_count > avg_hourly * 1.5:
        insights.append(
            RawInsight(
                insight_type="pattern",
                text=f"Peak traffic at {peak_h:02d}:00 ({peak_count} events) is {peak_count / avg_hourly:.1f}x the hourly average — consider increasing staffing during this window",
                evidence=[f"peak={peak_count}", f"avg={avg_hourly:.0f}"],
                hour=peak_h,
            )
        )

    min_h = min(by_hour, key=by_hour.get)
    min_count = by_hour[min_h]
    if min_count < avg_hourly * 0.3 and len(by_hour) > 3:
        insights.append(
            RawInsight(
                insight_type="recommendation",
                text=f"Low activity at {min_h:02d}:00 ({min_count} events, {min_count / avg_hourly:.0%} of average) — opportunity to reduce staffing or schedule maintenance",
                evidence=[f"min={min_count}", f"avg={avg_hourly:.0f}"],
                hour=min_h,
            )
        )

    morning = sum(by_hour.get(h, 0) for h in range(6, 12))
    afternoon = sum(by_hour.get(h, 0) for h in range(12, 18))
    if morning > 0 and afternoon > 0:
        ratio = morning / afternoon
        if ratio > 1.5:
            insights.append(
                RawInsight(
                    insight_type="pattern",
                    text=f"Morning traffic ({morning} events) is {ratio:.1f}x afternoon ({afternoon} events) — suggests business/commuter-dominant location",
                    evidence=[f"morning={morning}", f"afternoon={afternoon}"],
                )
            )
        elif ratio < 0.67:
            insights.append(
                RawInsight(
                    insight_type="pattern",
                    text=f"Afternoon traffic ({afternoon} events) is {1 / ratio:.1f}x morning ({morning} events) — suggests retail/leisure-dominant location",
                    evidence=[f"morning={morning}", f"afternoon={afternoon}"],
                )
            )

    return insights


def behavioral_insights(
    p: dict, events: list[dict], scene_type: str = "general"
) -> list[RawInsight]:
    insights: list[RawInsight] = []
    total = p["total"] or 1
    is_security = scene_type == "security"

    walking = p["activities"].get("walking", 0)
    standing = p["activities"].get("standing", 0)
    sitting = p["activities"].get("sitting", 0)
    stationary = standing + sitting

    if walking + stationary > 4:
        motion_ratio = walking / (walking + stationary) * 100
        if motion_ratio > 75:
            action = (
                "verify all are authorized and badged"
                if is_security
                else "consider grab-and-go format"
            )
            insights.append(
                RawInsight(
                    insight_type="pattern",
                    text=f"{motion_ratio:.0f}% of people are in transit ({walking} walking vs {stationary} stationary) — {action}",
                    evidence=[f"walking={walking}", f"stationary={stationary}"],
                )
            )
        elif motion_ratio < 40:
            action = (
                "verify loitering is authorized activity"
                if is_security
                else "optimize for dwell time and upselling"
            )
            insights.append(
                RawInsight(
                    insight_type="pattern",
                    text=f"{100 - motion_ratio:.0f}% stationary ({stationary} standing/sitting vs {walking} walking) — {action}",
                    evidence=[f"walking={walking}", f"stationary={stationary}"],
                )
            )

    bags = p["activities"].get("carrying_bag", 0)
    if bags > 1:
        pct = bags / total * 100
        bag_action = (
            "verify items against asset removal policy"
            if is_security
            else "suggests shopping activity or commuter traffic"
        )
        insights.append(
            RawInsight(
                insight_type="pattern",
                text=f"{pct:.0f}% carrying bags/backpacks ({bags}/{total} events) — {bag_action}",
                evidence=[f"bags={bags}"],
            )
        )

    if not is_security:
        phone = p["activities"].get("on_phone", 0)
        if phone > 1:
            pct = phone / total * 100
            insights.append(
                RawInsight(
                    insight_type="pattern",
                    text=f"{pct:.0f}% using phones ({phone} observations) — high mobile engagement, consider mobile ordering/app promotions",
                    evidence=[f"phone={phone}"],
                )
            )

    return insights


def temporal_insights(p: dict, events: list[dict]) -> list[RawInsight]:
    insights: list[RawInsight] = []
    by_hour = p["events_by_hour"]

    if len(by_hour) < 4:
        return insights

    business_hours = range(8, 20)
    gap_start = None
    for h in business_hours:
        if by_hour.get(h, 0) == 0:
            if gap_start is None:
                gap_start = h
        else:
            if gap_start is not None and h - gap_start >= 2:
                insights.append(
                    RawInsight(
                        insight_type="anomaly",
                        text=f"No activity detected {gap_start:02d}:00-{h:02d}:00 ({h - gap_start} hours) during business hours — investigate if camera issue or genuine low traffic",
                        evidence=[f"gap_hours={h - gap_start}"],
                        hour=gap_start,
                    )
                )
            gap_start = None

    late_events = sum(by_hour.get(h, 0) for h in range(22, 24)) + sum(
        by_hour.get(h, 0) for h in range(0, 6)
    )
    if late_events > 3:
        insights.append(
            RawInsight(
                insight_type="anomaly",
                text=f"{late_events} events detected during off-hours (22:00-06:00) — review for security concerns or after-hours operations",
                evidence=[f"late_events={late_events}"],
            )
        )

    return insights


def retail_insights(p: dict, events: list[dict]) -> list[RawInsight]:
    insights: list[RawInsight] = []
    drinks = p["drinks"]

    tall = drinks.get("tall", 0)
    grande = drinks.get("grande", 0)
    venti = drinks.get("venti", 0)
    coffee = drinks.get("coffee", 0)
    total_sized = tall + grande + venti

    if total_sized > 3:
        asp = (tall * 4.25 + grande * 5.45 + venti * 6.25) / total_sized
        insights.append(
            RawInsight(
                insight_type="comparison",
                text=f"Observed drink ASP ${asp:.2f} (tall={tall}, grande={grande}, venti={venti}) vs SBUX reported ~$5.50 — {'bullish' if asp > 5.50 else 'bearish'} signal for average ticket",
                evidence=[
                    f"tall={tall}",
                    f"grande={grande}",
                    f"venti={venti}",
                    f"asp=${asp:.2f}",
                ],
            )
        )

    if coffee > 3 and p["activities"].get("with_laptop", 0) > 0:
        laptop = p["activities"]["with_laptop"]
        insights.append(
            RawInsight(
                insight_type="correlation",
                text=f"{laptop} laptop users observed among {coffee} coffee drinkers — indicates work-from-cafe segment with longer dwell time and higher spend potential",
                evidence=[f"laptops={laptop}", f"coffee={coffee}"],
            )
        )

    ordering = p["activities"].get("ordering", 0)
    browsing = p["activities"].get("browsing", 0)
    if ordering > 2:
        total = p["total"] or 1
        order_rate = ordering / total * 100
        insights.append(
            RawInsight(
                insight_type="pattern",
                text=f"{order_rate:.0f}% actively ordering ({ordering}/{total} events) — high conversion rate indicates strong purchase intent at this location",
                evidence=[f"ordering={ordering}", f"total={total}"],
            )
        )

    if browsing > 2 and ordering > 0 and browsing >= ordering:
        browse_to_order = min(100, ordering / browsing * 100)
        insights.append(
            RawInsight(
                insight_type="correlation",
                text=f"{browsing} browsing events → {ordering} orders ({browse_to_order:.0f}% conversion) — optimize display placement to increase browse-to-purchase conversion",
                evidence=[f"browsing={browsing}", f"ordering={ordering}"],
            )
        )

    return insights
