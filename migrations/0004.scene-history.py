"""Create cortex.scene_history table"""

from yoyo import step

steps = [
    step(
        """
        CREATE TABLE IF NOT EXISTS cortex.scene_history (
            id SERIAL PRIMARY KEY,
            camera_id TEXT NOT NULL,
            timestamp TIMESTAMPTZ NOT NULL,
            hour INTEGER, dow INTEGER,
            scene_type TEXT, activity_level TEXT, mood TEXT,
            people_count INTEGER DEFAULT 0, vehicle_count INTEGER DEFAULT 0,
            activities_json JSONB DEFAULT '[]',
            weather TEXT, local_time TEXT
        )
    """,
        "DROP TABLE IF EXISTS cortex.scene_history",
    ),
    step(
        "CREATE INDEX IF NOT EXISTS idx_scene_camera_ts ON cortex.scene_history(camera_id, timestamp)"
    ),
]
