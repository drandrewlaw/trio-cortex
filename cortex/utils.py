"""Shared utility functions for entity key generation."""

from __future__ import annotations


def vehicle_key(v: dict) -> str:
    """Create a deduplication key for a vehicle entity."""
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


def person_key(p: dict) -> str:
    """Create a deduplication key for a person entity."""
    role = p.get("role", "").lower()
    attire = p.get("attire", p.get("appearance", "")).lower()
    action = p.get("action", "").lower()
    if not attire and not role and not action:
        return ""
    key = attire or role or action
    return key.strip()[:60]  # cap length for reasonable keys
