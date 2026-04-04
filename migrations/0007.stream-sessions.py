"""Create cortex.stream_sessions table"""

from yoyo import step

steps = [
    step(
        """
        CREATE TABLE IF NOT EXISTS cortex.stream_sessions (
            session_id TEXT PRIMARY KEY,
            provider_type TEXT NOT NULL,
            source_url TEXT NOT NULL,
            state TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            activated_at TIMESTAMPTZ,
            closed_at TIMESTAMPTZ,
            metadata_json JSONB DEFAULT '{}',
            error TEXT,
            retry_count INTEGER DEFAULT 0
        )
    """,
        "DROP TABLE IF EXISTS cortex.stream_sessions",
    ),
    step(
        "CREATE INDEX IF NOT EXISTS idx_stream_sessions_state ON cortex.stream_sessions(state)"
    ),
]
