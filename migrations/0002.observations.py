"""Create cortex.observations table"""

from yoyo import step

steps = [
    step(
        """
        CREATE TABLE IF NOT EXISTS cortex.observations (
            id TEXT PRIMARY KEY,
            timestamp TIMESTAMPTZ NOT NULL,
            camera_id TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            scene_type TEXT DEFAULT '',
            activity_level TEXT DEFAULT '',
            people_count INTEGER DEFAULT 0,
            vehicle_count INTEGER DEFAULT 0,
            trigger_reason TEXT DEFAULT '',
            vjepa_change_score REAL DEFAULT 0,
            severity TEXT DEFAULT 'info',
            frame_path TEXT DEFAULT '',
            entities_json JSONB DEFAULT '{}',
            context_json JSONB DEFAULT '{}',
            hour INTEGER DEFAULT 0,
            dow INTEGER DEFAULT 0,
            session_id TEXT
        )
    """,
        "DROP TABLE IF EXISTS cortex.observations",
    ),
    step(
        "CREATE INDEX IF NOT EXISTS idx_obs_camera_ts ON cortex.observations(camera_id, timestamp)"
    ),
    step(
        "CREATE INDEX IF NOT EXISTS idx_obs_camera_hour ON cortex.observations(camera_id, hour, dow)"
    ),
    step(
        "CREATE INDEX IF NOT EXISTS idx_obs_severity ON cortex.observations(severity, timestamp)"
    ),
    step(
        "CREATE INDEX IF NOT EXISTS idx_obs_entities ON cortex.observations USING GIN (entities_json)"
    ),
]
