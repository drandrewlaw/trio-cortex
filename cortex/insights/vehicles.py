from __future__ import annotations

from cortex.insights.types import RawInsight


def vehicle_insights(p: dict, events: list[dict]) -> list[RawInsight]:
    insights: list[RawInsight] = []

    if p["vehicle_events"] < 2:
        return insights

    total = p["total"] or 1
    vehicle_pct = p["vehicle_events"] / total * 100

    if p["vehicle_events"] >= 3 and vehicle_pct > 15:
        insights.append(
            RawInsight(
                insight_type="pattern",
                text=f"{vehicle_pct:.0f}% vehicle traffic ({p['vehicle_events']}/{total} events) — consider optimizing parking layout and traffic flow for this volume",
                evidence=[f"vehicles={p['vehicle_events']}", f"total={total}"],
            )
        )

    delivery = p["vehicles"].get("delivery", 0)
    if delivery > 0:
        insights.append(
            RawInsight(
                insight_type="pattern",
                text=f"{delivery} delivery vehicle event(s) observed — consider designating delivery windows to reduce congestion during peak hours",
                evidence=[f"delivery={delivery}"],
            )
        )

    cars = p["vehicles"].get("car", 0) + p["vehicles"].get("suv", 0)
    trucks = p["vehicles"].get("truck", 0)
    if cars + trucks > 5 and trucks > cars:
        insights.append(
            RawInsight(
                insight_type="pattern",
                text=f"Truck-dominant vehicle mix ({trucks} trucks vs {cars} cars) — suggests service/construction area rather than retail",
                evidence=[f"trucks={trucks}", f"cars={cars}"],
            )
        )

    return insights
