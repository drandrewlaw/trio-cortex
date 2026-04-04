"""Create cortex.cached_reports table"""

from yoyo import step

steps = [
    step(
        """
        CREATE TABLE IF NOT EXISTS cortex.cached_reports (
            id TEXT PRIMARY KEY,
            report_type TEXT NOT NULL,
            camera_id TEXT DEFAULT '',
            date TEXT NOT NULL,
            report_text TEXT NOT NULL,
            metrics_json JSONB DEFAULT '{}',
            generated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
    """,
        "DROP TABLE IF EXISTS cortex.cached_reports",
    ),
]
