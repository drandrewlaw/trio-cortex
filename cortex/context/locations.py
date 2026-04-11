from __future__ import annotations

# Camera location registry
CAMERA_LOCATIONS = {
    "cam_timessquare": {
        "location": "New York, NY",
        "timezone": "America/New_York",
        "tz_offset": -4,
        "scene_type": "traffic",
        "context_hints": ["tourist area", "24/7 activity", "NYPD presence"],
        "source": "auto",
    },
    "cam_taipei": {
        "location": "Taipei, Taiwan",
        "timezone": "Asia/Taipei",
        "tz_offset": 8,
        "scene_type": "traffic",
        "context_hints": ["temple area", "scooter traffic", "tropical climate"],
        "source": "auto",
    },
    "cam_dublin_templebar": {
        "location": "Dublin, Ireland",
        "timezone": "Europe/Dublin",
        "tz_offset": 1,
        "scene_type": "retail",
        "context_hints": ["pub district", "tourist area", "cobblestone street"],
        "source": "auto",
    },
    "cam_bikeshop": {
        "location": "Marco Island, FL",
        "timezone": "America/New_York",
        "tz_offset": -4,
        "scene_type": "parking",
        "context_hints": ["bike shop", "beach town", "seasonal tourism"],
        "source": "auto",
    },
    "cam_midway_airport": {
        "location": "Chicago, IL",
        "timezone": "America/Chicago",
        "tz_offset": -5,
        "scene_type": "security",
        "context_hints": ["runway view", "flight operations", "weather-sensitive"],
        "source": "auto",
    },
    "cam_home_front": {
        "location": "San Francisco Bay Area, CA",
        "timezone": "America/Los_Angeles",
        "tz_offset": -7,
        "scene_type": "residential",
        "context_hints": ["suburban", "quiet neighborhood"],
        "source": "auto",
    },
}
