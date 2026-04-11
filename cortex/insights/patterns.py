"""Compiled regex patterns for event description matching."""

from __future__ import annotations

import re

ACTIVITY_PATTERNS: dict[str, re.Pattern[str]] = {
    "walking": re.compile(r"\b(walk(?:ing|s)?|crossing|strolling|briskly)\b", re.I),
    "standing": re.compile(r"\b(stand(?:ing|s)?|waiting|stationary|idling)\b", re.I),
    "running": re.compile(r"\b(run(?:ning|s)?|jogging|sprinting)\b", re.I),
    "sitting": re.compile(r"\b(sit(?:ting|s)?|seated)\b", re.I),
    "carrying_bag": re.compile(
        r"\b(bag|backpack|tote|suitcase|carrying.*bag|laptop bag)\b", re.I
    ),
    "carrying_briefcase": re.compile(r"\b(briefcase|attache)\b", re.I),
    "driving": re.compile(r"\b(driv(?:ing|es?)|pulling in)\b", re.I),
    "parking": re.compile(r"\b(park(?:ed|ing)|parked)\b", re.I),
    "on_phone": re.compile(r"\b(phone|calling|talking on)\b", re.I),
    "with_laptop": re.compile(r"\blaptop\b", re.I),
    "group": re.compile(
        r"\b(group|together|couple|pair|two|three|four|family)\b", re.I
    ),
    "ordering": re.compile(
        r"\b(order(?:ing|s|ed)?|buying|purchasing|paying|mobile order|queue|in line|waiting in)\b",
        re.I,
    ),
    "browsing": re.compile(
        r"\b(brows(?:ing|es)?|looking at|checking out|display|menu)\b", re.I
    ),
}

GENDER_PATTERNS: dict[str, re.Pattern[str]] = {
    "male": re.compile(r"\b(male|man|boy|gentleman|his\b)", re.I),
    "female": re.compile(r"\b(female|woman|girl|lady|her\b)", re.I),
}

AGE_PATTERNS: dict[str, re.Pattern[str]] = {
    "young": re.compile(
        r"\b(young|youth|teen|child|kid|20s|young adult|teenager)\b", re.I
    ),
    "middle_aged": re.compile(r"\b(middle.?aged?|30s|40s|50s|mid-\d0s)\b", re.I),
    "elderly": re.compile(
        r"\b(elderly|older|senior|aged|walking stick|wheelchair)\b", re.I
    ),
}

ATTIRE_PATTERNS: dict[str, re.Pattern[str]] = {
    "business": re.compile(
        r"\b(suit|business|blazer|tie|professional|attire|polo)\b", re.I
    ),
    "casual": re.compile(r"\b(hoodie|jeans|t-shirt|casual|sneakers|athletic)\b", re.I),
    "uniform": re.compile(
        r"\b(uniform|vest|scrubs|chef|guard|security|construction|maintenance|hard hat)\b",
        re.I,
    ),
}

VEHICLE_PATTERNS: dict[str, re.Pattern[str]] = {
    "car": re.compile(
        r"\b(car|sedan|coupe|civic|camry|tesla|bmw|honda|ford|toyota)\b", re.I
    ),
    "suv": re.compile(r"\b(suv|x5|rav4)\b", re.I),
    "truck": re.compile(r"\b(truck|pickup|f-150)\b", re.I),
    "delivery": re.compile(r"\b(ups|fedex|delivery|dolly|packages)\b", re.I),
}

DRINK_PATTERNS: dict[str, re.Pattern[str]] = {
    "tall": re.compile(r"\btall\b", re.I),
    "grande": re.compile(r"\bgrande\b", re.I),
    "venti": re.compile(r"\bventi\b", re.I),
    "coffee": re.compile(
        r"\b(coffee|latte|cappuccino|frappuccino|espresso|cup)\b", re.I
    ),
}

SECURITY_PATTERNS: dict[str, re.Pattern[str]] = {
    "badge": re.compile(r"\b(badge|lanyard|id card|credential|badged)\b", re.I),
    "suspicious": re.compile(
        r"\b(suspicious|looking around|loitering|dark clothing|perimeter|lingering|unidentified|unknown)\b",
        re.I,
    ),
    "locked": re.compile(r"\b(lock(?:ing|ed)|securing|checking.*door)\b", re.I),
    "unauthorized": re.compile(
        r"\b(unauthorized|tailgat|piggyback|propped|without badge|no badge|expired|unaccompanied|unescorted)\b",
        re.I,
    ),
    "after_hours": re.compile(
        r"\b(after.?hours?|night|02:|03:|04:|05:|01:|00:|late night)\b", re.I
    ),
    "patrol": re.compile(
        r"\b(patrol|rounds|guard station|shift change|escort)\b", re.I
    ),
    "alarm": re.compile(r"\b(alarm|emergency|triggered|blind spot|unattended)\b", re.I),
}
