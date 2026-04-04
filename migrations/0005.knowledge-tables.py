"""Create cortex.activity_patterns, tracked_entities, scene_profiles"""

from yoyo import step

steps = [
    step(
        """
        CREATE TABLE IF NOT EXISTS cortex.activity_patterns (
            id SERIAL PRIMARY KEY,
            camera_id TEXT NOT NULL,
            activity TEXT NOT NULL,
            times_observed INTEGER DEFAULT 1,
            typical_hours_json JSONB DEFAULT '[]',
            typical_days_json JSONB DEFAULT '[]',
            first_seen TIMESTAMPTZ,
            last_seen TIMESTAMPTZ,
            UNIQUE(camera_id, activity)
        )
    """,
        "DROP TABLE IF EXISTS cortex.activity_patterns",
    ),
    step(
        """
        CREATE TABLE IF NOT EXISTS cortex.tracked_entities (
            entity_id TEXT PRIMARY KEY,
            camera_id TEXT NOT NULL,
            entity_type TEXT,
            appearance_key TEXT,
            display_name TEXT,
            user_label TEXT,
            times_seen INTEGER DEFAULT 0,
            is_regular INTEGER DEFAULT 0,
            confidence REAL DEFAULT 0,
            first_seen TIMESTAMPTZ,
            last_seen TIMESTAMPTZ,
            spatial_cluster_json JSONB DEFAULT '[0,0]',
            visit_timestamps_json JSONB DEFAULT '[]',
            notes TEXT DEFAULT ''
        )
    """,
        "DROP TABLE IF EXISTS cortex.tracked_entities",
    ),
    step(
        "CREATE INDEX IF NOT EXISTS idx_entity_camera ON cortex.tracked_entities(camera_id)"
    ),
    step(
        """
        CREATE TABLE IF NOT EXISTS cortex.scene_profiles (
            camera_id TEXT PRIMARY KEY,
            dominant_scene_type TEXT DEFAULT '',
            entity_type_counts_json JSONB DEFAULT '{}',
            behavior_counts_json JSONB DEFAULT '{}',
            hourly_baselines_json JSONB DEFAULT '{}',
            total_observations INTEGER DEFAULT 0
        )
    """,
        "DROP TABLE IF EXISTS cortex.scene_profiles",
    ),
]
