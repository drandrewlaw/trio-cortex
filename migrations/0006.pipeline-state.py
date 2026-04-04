"""Create cortex.pipeline_state and cortex.external_context"""

from yoyo import step

steps = [
    step(
        """
        CREATE TABLE IF NOT EXISTS cortex.pipeline_state (
            camera_id TEXT NOT NULL,
            key TEXT NOT NULL,
            value_float REAL,
            value_text TEXT,
            updated_at TIMESTAMPTZ DEFAULT NOW(),
            PRIMARY KEY (camera_id, key)
        )
    """,
        "DROP TABLE IF EXISTS cortex.pipeline_state",
    ),
    step(
        """
        CREATE TABLE IF NOT EXISTS cortex.external_context (
            camera_id TEXT NOT NULL,
            timestamp TIMESTAMPTZ NOT NULL,
            context_type TEXT NOT NULL,
            data_json JSONB NOT NULL,
            PRIMARY KEY (camera_id, timestamp, context_type)
        )
    """,
        "DROP TABLE IF EXISTS cortex.external_context",
    ),
]
