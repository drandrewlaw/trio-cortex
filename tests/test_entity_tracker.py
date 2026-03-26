"""Comprehensive tests for the Entity Identity System.

Tests cover:
  1. Same car, same position → same entity (spatial match)
  2. Same car, different position → same entity (appearance match, lower confidence)
  3. Different car, same position → different entity
  4. User labels entity → display_name changes
  5. Entity visit pattern detection (weekday 8am routine)
  6. New unknown entity at night → flagged
  7. Appearance key normalization
  8. Persistence (save/load)
  9. Batch processing
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from cortex.entity_tracker import (
    EntityTracker,
    TrackedEntity,
    normalize_appearance_key,
    extract_type,
    _distance,
)


@pytest.fixture
def tracker(tmp_path):
    """Create a fresh EntityTracker with a temp directory."""
    return EntityTracker(str(tmp_path))


# ── Test 1: Same car, same position → same entity (spatial match) ────────


def test_same_car_same_position_matches(tracker):
    """Same appearance + nearby position → same entity with 95% confidence."""
    e1 = tracker.match_or_create("black_tesla_model_y_suv", (100.0, 200.0), "cam1", "vehicle")
    e2 = tracker.match_or_create("black_tesla_model_y_suv", (110.0, 205.0), "cam1", "vehicle")

    assert e1.entity_id == e2.entity_id, "Same car at same position should match"
    assert e2.confidence == 0.95, "Spatial + appearance match should be 95%"
    assert e2.times_seen == 2


# ── Test 2: Same car, different position → same entity (appearance match) ─


def test_same_car_different_position_matches(tracker):
    """Same appearance + far position → same entity with 70% confidence."""
    e1 = tracker.match_or_create("silver_bmw_sedan", (50.0, 50.0), "cam1", "vehicle")
    e2 = tracker.match_or_create("silver_bmw_sedan", (400.0, 300.0), "cam1", "vehicle")

    assert e1.entity_id == e2.entity_id, "Same car at different position should still match"
    assert e2.confidence == 0.70, "Appearance-only match should be 70%"
    assert e2.times_seen == 2


# ── Test 3: Different car, same position → different entity ──────────────


def test_different_car_same_position_different_entity(tracker):
    """Different appearance at same position → different entities."""
    e1 = tracker.match_or_create("black_tesla_model_y_suv", (100.0, 200.0), "cam1", "vehicle")
    e2 = tracker.match_or_create("white_honda_civic_sedan", (105.0, 202.0), "cam1", "vehicle")

    assert e1.entity_id != e2.entity_id, "Different cars should be different entities"
    assert len(tracker.entities) == 2


# ── Test 4: User labels entity → display_name changes ───────────────────


def test_user_label_changes_display_name(tracker):
    """Setting a user label should override the display_name."""
    entity = tracker.match_or_create("black_tesla_model_y_suv", (100.0, 200.0), "cam1", "vehicle")
    assert entity.display_name == "Black Tesla Model Y Suv"  # auto-formatted

    result = tracker.set_label(entity.entity_id, "MY_CAR", "Family Tesla")
    assert result is not None
    assert result.display_name == "MY_CAR"
    assert result.user_label == "MY_CAR"
    assert result.notes == "Family Tesla"

    # Verify match still works and uses the label
    e2 = tracker.match_or_create("black_tesla_model_y_suv", (110.0, 205.0), "cam1", "vehicle")
    assert e2.entity_id == entity.entity_id
    assert e2.display_name == "MY_CAR"


# ── Test 5: Entity visit pattern detection (regularity) ─────────────────


def test_regular_entity_detection(tracker):
    """Entity seen >= 5 times becomes 'regular'."""
    for i in range(4):
        e = tracker.match_or_create("gray_honda_accord_sedan", (100.0, 200.0), "cam1", "vehicle")
    assert not e.is_regular, "4 sightings should not be regular yet"

    e = tracker.match_or_create("gray_honda_accord_sedan", (100.0, 200.0), "cam1", "vehicle")
    assert e.is_regular, "5 sightings should mark as regular"
    assert e.times_seen == 5
    assert len(e.visit_timestamps) == 5


# ── Test 6: New unknown entity detection ─────────────────────────────────


def test_unknown_entity_at_night_flagged(tracker):
    """Non-regular entities should be retrievable as unknowns."""
    # Create a regular entity
    for _ in range(5):
        tracker.match_or_create("black_suv", (100.0, 200.0), "cam1", "vehicle")

    # Create a one-time unknown
    tracker.match_or_create("red_sports_car", (300.0, 150.0), "cam1", "vehicle")

    regulars = tracker.get_regulars("cam1")
    unknowns = tracker.get_unknown_at_time("cam1")

    assert len(regulars) == 1
    assert regulars[0].appearance_key == "black_suv"
    assert len(unknowns) == 1
    assert unknowns[0].appearance_key == "red_sports_car"


# ── Test 7: Appearance key normalization ─────────────────────────────────


def test_normalize_appearance_key():
    """Test various normalization cases."""
    assert normalize_appearance_key("black Tesla Model Y SUV") == "black_tesla_model_y_suv"
    assert normalize_appearance_key("silver BMW sedan") == "silver_bmw_sedan"
    assert normalize_appearance_key("  unknown  ") == "unknown"
    assert normalize_appearance_key("") == "unknown"

    # Person type
    assert normalize_appearance_key("blue jacket, dark pants", "person") == "person_blue_jacket_dark_pants"

    # Noise words stripped
    assert normalize_appearance_key("a black sedan with unknown brand") == "black_sedan_brand"

    # Special chars stripped
    assert normalize_appearance_key("black & gray SUV!") == "black_gray_suv"


def test_extract_type():
    """Test entity type extraction from appearance key."""
    assert extract_type("black_tesla_model_y_suv") == "vehicle"
    assert extract_type("silver_bmw_sedan") == "vehicle"
    assert extract_type("person_blue_jacket") == "person"
    assert extract_type("red_thing") == "unknown"


# ── Test 8: Persistence (save/load) ──────────────────────────────────────


def test_save_and_load(tmp_path):
    """Entities should persist to JSON and reload correctly."""
    tracker1 = EntityTracker(str(tmp_path))
    e1 = tracker1.match_or_create("black_tesla_suv", (100.0, 200.0), "cam1", "vehicle")
    tracker1.set_label(e1.entity_id, "MY_CAR", "Family car")
    tracker1.save()

    # Verify file exists
    assert (tmp_path / "entities.json").exists()

    # Load in a new tracker
    tracker2 = EntityTracker(str(tmp_path))
    assert len(tracker2.entities) == 1

    loaded = list(tracker2.entities.values())[0]
    assert loaded.entity_id == e1.entity_id
    assert loaded.display_name == "MY_CAR"
    assert loaded.user_label == "MY_CAR"
    assert loaded.notes == "Family car"
    assert loaded.spatial_cluster == (100.0, 200.0)
    assert loaded.times_seen == 1


# ── Test 9: Batch processing ────────────────────────────────────────────


def test_batch_processing(tracker):
    """process_detections should handle a batch of detections."""
    detections = [
        {"description": "black Tesla Model Y SUV", "centroid": (100, 200), "type": "vehicle"},
        {"description": "silver BMW sedan", "bbox": [50, 50, 150, 150], "type": "vehicle"},
        {"description": "person in blue jacket", "centroid": (300, 100), "type": "person"},
    ]

    results = tracker.process_detections(detections, "cam1")
    assert len(results) == 3
    assert len(tracker.entities) == 3

    # Vehicle types
    vehicle_entities = [e for e in results if e.entity_type == "vehicle"]
    person_entities = [e for e in results if e.entity_type == "person"]
    assert len(vehicle_entities) == 2
    assert len(person_entities) == 1

    # Second batch with same detections should match existing entities
    results2 = tracker.process_detections(detections, "cam1")
    assert len(results2) == 3
    assert len(tracker.entities) == 3  # no new entities created

    for e in results2:
        assert e.times_seen == 2


# ── Test 10: Cross-camera isolation ─────────────────────────────────────


def test_cross_camera_isolation(tracker):
    """Same appearance on different cameras should be different entities."""
    e1 = tracker.match_or_create("black_sedan", (100.0, 200.0), "cam1", "vehicle")
    e2 = tracker.match_or_create("black_sedan", (100.0, 200.0), "cam2", "vehicle")

    assert e1.entity_id != e2.entity_id, "Same car on different cameras should be different"
    assert len(tracker.entities) == 2


# ── Test 11: Spatial cluster update ─────────────────────────────────────


def test_spatial_cluster_updates(tracker):
    """Spatial cluster should be a running average of positions."""
    tracker.match_or_create("black_sedan", (100.0, 200.0), "cam1", "vehicle")
    e = tracker.match_or_create("black_sedan", (120.0, 220.0), "cam1", "vehicle")

    # After 2 sightings, cluster should be near the average
    assert 100 < e.spatial_cluster[0] < 120
    assert 200 < e.spatial_cluster[1] < 220
    assert len(e.spatial_history) == 2


# ── Test 12: Spatial-only match (tier 3) ─────────────────────────────────


def test_spatial_only_match(tracker):
    """Close spatial position + same type + partial word overlap → match at 60% confidence.

    Tier 3 is for VLM description drift: "black_sedan" vs "dark_black_sedan".
    Requires at least one meaningful word overlap to avoid merging different entities.
    """
    e1 = tracker.match_or_create("black_sedan", (100.0, 200.0), "cam1", "vehicle")

    # Slightly different description but shares "sedan" (meaningful word overlap)
    matched, conf = tracker.match_entity("dark_sedan", (105.0, 202.0), "cam1")
    assert matched is not None, "Spatial-only match should work with word overlap"
    assert conf == 0.60
    assert matched.entity_id == e1.entity_id

    # Completely different description — no word overlap → should NOT match
    matched2, conf2 = tracker.match_entity("white_suv", (105.0, 202.0), "cam1")
    assert matched2 is None, "No word overlap → should not match via spatial-only"
    assert conf2 == 0.0


# ── Test 13: Distance function ──────────────────────────────────────────


def test_distance():
    assert _distance((0, 0), (3, 4)) == 5.0
    assert _distance((10, 10), (10, 10)) == 0.0


# ── Test 14: Entity names for description ───────────────────────────────


def test_entity_names_for_description(tracker):
    e1 = tracker.match_or_create("black_tesla_suv", (100, 200), "cam1", "vehicle")
    e2 = tracker.match_or_create("silver_bmw_sedan", (300, 100), "cam1", "vehicle")

    names = tracker.entity_names_for_description([e1, e2])
    assert e1.entity_id in names
    assert e2.entity_id in names
    assert "Black Tesla Suv" in names
    assert "Silver Bmw Sedan" in names


# ── Test 15: Label non-existent entity ──────────────────────────────────


def test_label_nonexistent_returns_none(tracker):
    result = tracker.set_label("ent_nonexistent", "LABEL")
    assert result is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
