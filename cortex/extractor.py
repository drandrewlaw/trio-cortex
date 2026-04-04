"""Entity extraction from VLM event descriptions.

Converts raw text descriptions into structured Person/Vehicle/Action entities.
Pure regex — no LLM calls needed for extraction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Person:
    """A person observed by a camera."""

    id: str
    attire: str = "unknown"  # business, casual, uniform, athletic
    items: list[str] = field(default_factory=list)
    age_group: str = "unknown"  # young, middle_aged, elderly
    gender: str = "unknown"  # male, female
    drink_size: str = ""  # tall, grande, venti
    has_badge: bool = False


@dataclass
class Vehicle:
    """A vehicle observed by a camera."""

    id: str
    vehicle_type: str = "car"  # car, suv, truck, van, motorcycle
    color: str = ""
    brand: str = ""


@dataclass
class Entity:
    """An extracted entity from a camera event."""

    event_id: str
    timestamp: str
    camera_id: str
    camera_name: str
    person: Person | None = None
    vehicle: Vehicle | None = None
    action: str = "observed"  # entering, exiting, ordering, sitting, tailgating, patrol
    raw_description: str = ""


# ── Patterns ─────────────────────────────────────────────────────────────────

ATTIRE = {
    "business": r"\b(suit|business|blazer|tie|professional|polo|attire)\b",
    "casual": r"\b(hoodie|jeans|t-shirt|casual|sneakers)\b",
    "uniform": r"\b(uniform|vest|scrubs|chef|guard|security|construction|hard hat|maintenance|smock|ESD)\b",
    "athletic": r"\b(athletic|gym|workout|jogging|running wear)\b",
}

ITEMS = {
    "laptop": r"\blaptop\b",
    "bag": r"\b(bag|backpack|tote|suitcase|laptop bag)\b",
    "phone": r"\bphone\b",
    "badge": r"\b(badge|lanyard|credential)\b",
    "briefcase": r"\bbriefcase\b",
    "stroller": r"\bstroller\b",
    "branded_bags": r"\b(shopping bag|nordstrom|zara|h&m|branded)\b",
    "coffee": r"\b(coffee|latte|cappuccino|frappuccino|cold brew|americano|espresso|cup)\b",
    "food": r"\b(pastry|sandwich|muffin|cake|cookie|croissant|bagel|wrap|protein box)\b",
}

DRINKS = {"tall": r"\btall\b", "grande": r"\bgrande\b", "venti": r"\bventi\b"}
GENDER = {
    "male": r"\b(male|man|boy|gentleman|his\b)",
    "female": r"\b(female|woman|girl|lady|her\b)",
}
AGE = {
    "young": r"\b(young|youth|teen|child|20s|student)\b",
    "middle_aged": r"\b(middle.?aged?|30s|40s|50s)\b",
    "elderly": r"\b(elderly|older|senior|aged|walking stick|wheelchair)\b",
}

ACTIONS = {
    "entering": r"\b(enter|entering|arriving|walking.*toward|approaching|through.*door|through.*gate)\b",
    "exiting": r"\b(exit|exiting|leaving|departing|stream.*exit)\b",
    "ordering": r"\b(order|ordering|paying|buying|purchasing|counter|register)\b",
    "sitting": r"\b(sit|sitting|seated|settled|table)\b",
    "standing": r"\b(stand|standing|waiting|stationary)\b",
    "walking": r"\b(walk|walking|crossing|strolling|briskly|jogging)\b",
    "tailgating": r"\b(tailgat|piggyback|following closely)\b",
    "patrol": r"\b(patrol|rounds|security.*completing|guard.*round)\b",
    "delivery": r"\b(deliver|delivery|UPS|DHL|FedEx|packages|unloading)\b",
    "propped_door": r"\b(propped|door.*open|held.*open)\b",
    "unauthorized": r"\b(unauthorized|no badge|unidentified|expired|unescorted)\b",
}

VEHICLE_TYPES = {
    "car": r"\b(car|sedan|coupe|civic|camry|model 3)\b",
    "suv": r"\b(suv|x5|rav4|tucson)\b",
    "truck": r"\b(truck|pickup|f-150)\b",
    "van": r"\b(van|minivan)\b",
    "motorcycle": r"\b(motorcycle|bike|cyclist)\b",
}

VEHICLE_COLORS = [
    "white",
    "black",
    "silver",
    "gray",
    "red",
    "blue",
    "green",
    "yellow",
    "brown",
]
VEHICLE_BRANDS = [
    "toyota",
    "honda",
    "ford",
    "bmw",
    "tesla",
    "mercedes",
    "hyundai",
    "chevrolet",
    "nissan",
]


def extract_entity(event: dict) -> Entity:
    """Extract structured entities from a raw event dict."""
    desc = event.get("description", "")
    dl = desc.lower()
    eid = event.get("id", "")

    person = None
    vehicle = None

    # Check if this is a person event
    is_person = bool(
        re.search(
            r"\b(person|man|woman|boy|girl|employee|guard|driver|customer|crew|technician|contractor|visitor|couple|group|family)\b",
            dl,
        )
    )
    is_vehicle = bool(
        re.search(
            r"\b(car|truck|suv|van|vehicle|sedan|motorcycle|tesla|bmw|honda|ford)\b", dl
        )
    )

    if is_person:
        p = Person(id=f"p_{hash(desc) % 100000:05d}")
        for label, pat in ATTIRE.items():
            if re.search(pat, dl):
                p.attire = label
                break
        for label, pat in ITEMS.items():
            if re.search(pat, dl):
                p.items.append(label)
        for label, pat in DRINKS.items():
            if re.search(pat, dl):
                p.drink_size = label
                break
        for label, pat in GENDER.items():
            if re.search(pat, dl):
                p.gender = label
                break
        for label, pat in AGE.items():
            if re.search(pat, dl):
                p.age_group = label
                break
        p.has_badge = "badge" in p.items
        person = p

    if is_vehicle:
        v = Vehicle(id=f"v_{hash(desc) % 100000:05d}")
        for label, pat in VEHICLE_TYPES.items():
            if re.search(pat, dl):
                v.vehicle_type = label
                break
        for color in VEHICLE_COLORS:
            if color in dl:
                v.color = color
                break
        for brand in VEHICLE_BRANDS:
            if brand in dl:
                v.brand = brand
                break
        vehicle = v

    # Action
    action = "observed"
    for label, pat in ACTIONS.items():
        if re.search(pat, dl):
            action = label
            break

    return Entity(
        event_id=eid,
        timestamp=event.get("timestamp", ""),
        camera_id=event.get("camera_id", ""),
        camera_name=event.get("camera_name", ""),
        person=person,
        vehicle=vehicle,
        action=action,
        raw_description=desc,
    )
