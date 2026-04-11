from __future__ import annotations

from cortex.insights.types import RawInsight


def demographic_insights(p: dict, events: list[dict]) -> list[RawInsight]:
    insights: list[RawInsight] = []
    total_people = p["person_events"] or 1

    male = p["gender"].get("male", 0)
    female = p["gender"].get("female", 0)
    if male + female > 3:
        dominant = "male" if male > female else "female"
        pct = max(male, female) / (male + female) * 100
        if pct > 65:
            insights.append(
                RawInsight(
                    insight_type="pattern",
                    text=f"{pct:.0f}% {dominant} visitors ({max(male, female)}/{male + female}) — indicates {dominant}-skewed customer base, consider targeted marketing",
                    evidence=[f"male={male}", f"female={female}"],
                )
            )

    young = p["age"].get("young", 0)
    middle = p["age"].get("middle_aged", 0)
    elderly = p["age"].get("elderly", 0)
    total_age = young + middle + elderly
    if total_age > 3:
        dominant_age = max(
            [(young, "young"), (middle, "middle-aged"), (elderly, "elderly")],
            key=lambda x: x[0],
        )
        pct = dominant_age[0] / total_age * 100
        if pct > 50:
            insights.append(
                RawInsight(
                    insight_type="pattern",
                    text=f"Dominant age group: {dominant_age[1]} ({pct:.0f}% of identified visitors) — suggests tailoring product mix and pricing to this demographic",
                    evidence=[
                        f"young={young}",
                        f"middle_aged={middle}",
                        f"elderly={elderly}",
                    ],
                )
            )

    business = p["attire"].get("business", 0)
    casual = p["attire"].get("casual", 0)
    uniform = p["attire"].get("uniform", 0)
    total_attire = business + casual + uniform
    if total_attire > 3:
        if business > casual and business > uniform:
            pct = business / total_attire * 100
            insights.append(
                RawInsight(
                    insight_type="pattern",
                    text=f"{pct:.0f}% business attire ({business}/{total_attire} identified) indicates professional/high-income visitor profile — opportunity for premium offerings",
                    evidence=[
                        f"business={business}",
                        f"casual={casual}",
                        f"uniform={uniform}",
                    ],
                )
            )
        elif uniform > 3:
            pct = uniform / total_attire * 100
            insights.append(
                RawInsight(
                    insight_type="pattern",
                    text=f"{pct:.0f}% in work uniforms ({uniform}/{total_attire}) — indicates service/construction worker traffic, consider value-oriented offerings",
                    evidence=[f"uniform={uniform}"],
                )
            )

    group_pct = p["group_events"] / total_people * 100 if total_people > 0 else 0
    if p["group_events"] > 2 and group_pct > 15:
        insights.append(
            RawInsight(
                insight_type="pattern",
                text=f"{group_pct:.0f}% of visitors arrive in groups ({p['group_events']} group events) — indicates social destination; optimize for group seating and multi-item orders",
                evidence=[f"groups={p['group_events']}"],
            )
        )

    return insights
