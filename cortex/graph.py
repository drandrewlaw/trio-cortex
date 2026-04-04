"""In-memory knowledge graph — structured queries over extracted entities.

No Neo4j required. Entities stored in lists, queried with Python.
Can be swapped to Graphiti/Neo4j later without changing the API.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime

from cortex.extractor import Entity, extract_entity


class KnowledgeGraph:
    """In-memory knowledge graph built from camera events."""

    def __init__(self):
        self.entities: list[Entity] = []
        self._cameras: set[str] = set()

    def ingest_events(self, events: list[dict]) -> int:
        """Extract entities from raw events using regex. Returns count ingested."""
        count = 0
        for e in events:
            entity = extract_entity(e)
            self.entities.append(entity)
            self._cameras.add(entity.camera_name)
            count += 1
        return count

    @staticmethod
    def _normalize(val: str, valid: set[str], default: str = "unknown") -> str:
        """Normalize LLM output that may contain pipe-separated multi-values."""
        if not val or val == default:
            return default
        # If value contains "|", take the first valid option
        if "|" in val:
            for part in val.split("|"):
                part = part.strip().lower()
                if part in valid:
                    return part
            return default
        return val.lower().strip() if val.lower().strip() in valid else default

    def ingest_llm_entities(self, llm_results: list[dict]) -> int:
        """Ingest pre-extracted LLM entities (from run_extraction.py output)."""
        from cortex.extractor import Person, Vehicle, Entity

        VALID_ATTIRE = {"business", "casual", "uniform", "athletic", "unknown"}
        VALID_GENDER = {"male", "female", "unknown"}
        VALID_AGE = {"young", "middle_aged", "elderly", "unknown"}
        VALID_DRINK = {"tall", "grande", "venti", "none", ""}

        count = 0
        for r in llm_results:
            ent_data = r.get("entities", {})
            persons = ent_data.get("persons", [])
            vehicles = ent_data.get("vehicles", [])

            person = None
            if persons:
                p = persons[0]
                person = Person(
                    id=f"p_{hash(r.get('description', '')) % 100000:05d}",
                    attire=self._normalize(p.get("attire", "unknown"), VALID_ATTIRE),
                    items=p.get("items", []),
                    age_group=self._normalize(p.get("age_group", "unknown"), VALID_AGE),
                    gender=self._normalize(p.get("gender", "unknown"), VALID_GENDER),
                    drink_size=self._normalize(
                        p.get("drink_size", ""), VALID_DRINK, ""
                    ),
                    has_badge=p.get("has_badge", False),
                )

            vehicle = None
            if vehicles:
                v = vehicles[0]
                vehicle = Vehicle(
                    id=f"v_{hash(r.get('description', '')) % 100000:05d}",
                    vehicle_type=v.get("type", "car"),
                    color=v.get("color", ""),
                    brand=v.get("brand", ""),
                )

            entity = Entity(
                event_id=r.get("event_id", ""),
                timestamp=r.get("timestamp", ""),
                camera_id=r.get("camera_id", ""),
                camera_name=r.get("camera_name", ""),
                person=person,
                vehicle=vehicle,
                action=ent_data.get("action", "observed"),
                raw_description=r.get("description", ""),
            )
            self.entities.append(entity)
            self._cameras.add(entity.camera_name)
            count += 1
        return count

    @property
    def cameras(self) -> list[str]:
        return sorted(self._cameras)

    def _filter(self, camera: str = "") -> list[Entity]:
        if not camera:
            return self.entities
        return [e for e in self.entities if camera.lower() in e.camera_name.lower()]

    # ── Queries ───────────────────────────────────────────────────────────

    def affluence(self, camera: str = "") -> dict:
        """How affluent are the visitors at this location?"""
        ents = self._filter(camera)
        persons = [e.person for e in ents if e.person]
        total = len(persons) or 1

        attire = Counter(p.attire for p in persons if p.attire != "unknown")
        attire_all = Counter(
            p.attire for p in persons
        )  # including unknown, for display
        # Clean items: filter out drink orders and non-items
        VALID_ITEMS = {
            "laptop",
            "bag",
            "backpack",
            "phone",
            "badge",
            "briefcase",
            "stroller",
            "shopping bag",
            "headphones",
            "umbrella",
            "suitcase",
            "camera",
            "skateboard",
            "bicycle",
            "dog",
            "leash",
            "package",
            "packages",
            "clipboard",
            "hard hat",
            "flashlight",
            "radio",
            "server rails",
            "dolly",
            "boxes",
        }
        FOOD_ITEMS = {
            "croissant",
            "sandwich",
            "muffin",
            "cake",
            "cookie",
            "pastry",
            "bagel",
            "protein box",
            "breakfast wrap",
            "cake pop",
            "lemon loaf",
            "food",
            "blueberry muffin",
        }
        items_all = Counter()
        food_count = 0
        for p in persons:
            for item in p.items:
                item_lower = item.lower().strip()
                if any(v in item_lower for v in VALID_ITEMS):
                    items_all[item] += 1
                if any(f in item_lower for f in FOOD_ITEMS):
                    food_count += 1
        # Only count actual drink sizes, exclude "none", "", "unknown"
        drinks = Counter(
            p.drink_size
            for p in persons
            if p.drink_size
            and p.drink_size.lower() not in ("none", "unknown", "", "n/a")
        )

        known_attire = sum(attire.values()) or 1
        business_pct = attire.get("business", 0) / known_attire
        laptop_pct = items_all.get("laptop", 0) / total
        total_drinks = sum(drinks.values()) or 1
        large_pct = (drinks.get("grande", 0) + drinks.get("venti", 0)) / total_drinks

        asp = 0
        if total_drinks > 0:
            asp = (
                drinks.get("tall", 0) * 4.25
                + drinks.get("grande", 0) * 5.45
                + drinks.get("venti", 0) * 6.25
            ) / total_drinks

        score = min(100, round(business_pct * 40 + laptop_pct * 30 + large_pct * 30))

        food_attach_pct = (
            round(food_count / total_drinks * 100, 1) if total_drinks > 0 else 0
        )

        return {
            "total_persons": len(persons),
            "attire": {
                k: {"count": v, "pct": round(v / total * 100, 1)}
                for k, v in attire_all.most_common()
            },
            "items": {k: v for k, v in items_all.most_common(10)},
            "drinks": {k: v for k, v in drinks.most_common()},
            "asp": round(asp, 2),
            "food_count": food_count,
            "food_attach_pct": food_attach_pct,
            "laptop_pct": round(laptop_pct * 100, 1),
            "affluence_score": score,
            "affluence_label": "High"
            if score > 60
            else "Medium"
            if score > 25
            else "Low",
        }

    def security(self, camera: str = "") -> dict:
        """Security posture analysis."""
        ents = self._filter(camera)
        persons = [e.person for e in ents if e.person]
        entering = [e for e in ents if e.action == "entering"]
        badged = [e for e in entering if e.person and e.person.has_badge]

        return {
            "total_events": len(ents),
            "total_persons": len(persons),
            "entering_events": len(entering),
            "badged_entries": len(badged),
            "unbadged_entries": len(entering) - len(badged),
            "badge_compliance_pct": round(len(badged) / max(len(entering), 1) * 100, 1),
            "tailgating": len([e for e in ents if e.action == "tailgating"]),
            "propped_doors": len([e for e in ents if e.action == "propped_door"]),
            "unauthorized": len([e for e in ents if e.action == "unauthorized"]),
            "patrol_events": len([e for e in ents if e.action == "patrol"]),
            "delivery_events": len([e for e in ents if e.action == "delivery"]),
            "after_hours": len([e for e in ents if _is_after_hours(e.timestamp)]),
        }

    def traffic(self, camera: str = "") -> dict:
        """Foot traffic patterns by hour."""
        ents = self._filter(camera)
        by_hour: dict[int, int] = Counter()
        by_hour_action: dict[int, Counter] = defaultdict(Counter)

        for e in ents:
            h = _hour(e.timestamp)
            if h is not None:
                by_hour[h] += 1
                by_hour_action[h][e.action] += 1

        peak_h = max(by_hour, key=by_hour.get) if by_hour else 0
        total = sum(by_hour.values()) or 1

        return {
            "total_events": len(ents),
            "by_hour": {f"{h:02d}:00": c for h, c in sorted(by_hour.items())},
            "peak_hour": f"{peak_h:02d}:00",
            "peak_count": by_hour.get(peak_h, 0),
            "avg_hourly": round(total / max(len(by_hour), 1), 1),
        }

    def demographics(self, camera: str = "") -> dict:
        """Visitor demographics from extracted person entities."""
        ents = self._filter(camera)
        persons = [e.person for e in ents if e.person]
        total = len(persons) or 1

        return {
            "total": len(persons),
            "gender": {
                k: {"count": v, "pct": round(v / total * 100, 1)}
                for k, v in Counter(p.gender for p in persons).most_common()
            },
            "age": {
                k: {"count": v, "pct": round(v / total * 100, 1)}
                for k, v in Counter(p.age_group for p in persons).most_common()
            },
            "attire": {
                k: {"count": v, "pct": round(v / total * 100, 1)}
                for k, v in Counter(p.attire for p in persons).most_common()
            },
        }

    def intelligence(self, camera: str = "") -> list[dict]:
        """Emergent intelligence — cross-entity patterns that wouldn't be visible from individual events."""
        insights = []
        aff = self.affluence(camera)
        sec = self.security(camera)
        traf = self.traffic(camera)

        # Affluence signals
        if aff["affluence_score"] > 50:
            insights.append(
                {
                    "type": "affluence",
                    "severity": "info",
                    "text": f"High-value customer base: {aff['attire'].get('business', {}).get('pct', 0)}% business attire, {aff['laptop_pct']}% laptop users, ASP ${aff['asp']:.2f}",
                    "evidence": {
                        "affluence_score": aff["affluence_score"],
                        "asp": aff["asp"],
                    },
                }
            )

        # Security alerts
        if sec["tailgating"] > 0:
            insights.append(
                {
                    "type": "security",
                    "severity": "high",
                    "text": f"{sec['tailgating']} tailgating incident(s). Badge compliance: {sec['badge_compliance_pct']}%",
                    "evidence": {
                        "tailgating": sec["tailgating"],
                        "badge_compliance": sec["badge_compliance_pct"],
                    },
                }
            )

        if sec["propped_doors"] > 0:
            insights.append(
                {
                    "type": "security",
                    "severity": "high",
                    "text": f"{sec['propped_doors']} propped door event(s) — physical security breach",
                    "evidence": {"propped_doors": sec["propped_doors"]},
                }
            )

        if sec["after_hours"] > 2:
            insights.append(
                {
                    "type": "security",
                    "severity": "medium",
                    "text": f"{sec['after_hours']} after-hours access events — verify against authorized list",
                    "evidence": {"after_hours": sec["after_hours"]},
                }
            )

        # Traffic patterns
        if traf["peak_count"] > traf["avg_hourly"] * 2:
            insights.append(
                {
                    "type": "operations",
                    "severity": "info",
                    "text": f"Peak at {traf['peak_hour']} ({traf['peak_count']} events) is {traf['peak_count'] / traf['avg_hourly']:.1f}x average — consider staffing adjustment",
                    "evidence": {
                        "peak_hour": traf["peak_hour"],
                        "peak_count": traf["peak_count"],
                    },
                }
            )

        # Drink-based retail intelligence
        drinks = aff.get("drinks", {})
        if drinks:
            total_d = sum(drinks.values())
            if total_d > 5:
                food_attach = aff.get("food_attach_pct", 0)
                insights.append(
                    {
                        "type": "retail",
                        "severity": "info",
                        "text": f"Drink mix: tall={drinks.get('tall', 0)}, grande={drinks.get('grande', 0)}, venti={drinks.get('venti', 0)}. ASP ${aff['asp']:.2f} vs SBUX reported $5.50. Food attach {food_attach:.0f}%",
                        "evidence": {
                            "asp": aff["asp"],
                            "drinks": drinks,
                            "food_attach_pct": food_attach,
                        },
                    }
                )

        return insights


def _hour(ts: str) -> int | None:
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).hour
    except Exception:
        return None


def _is_after_hours(ts: str) -> bool:
    h = _hour(ts)
    return h is not None and (h < 6 or h >= 22)
