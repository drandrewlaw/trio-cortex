"""Create cortex.vjepa_vectors table with pgvector"""

from yoyo import step

steps = [
    step("CREATE EXTENSION IF NOT EXISTS vector"),
    step(
        """
        CREATE TABLE IF NOT EXISTS cortex.vjepa_vectors (
            id SERIAL PRIMARY KEY,
            camera_id TEXT NOT NULL,
            timestamp TIMESTAMPTZ NOT NULL,
            vector vector(768) NOT NULL,
            anomaly_score REAL DEFAULT 0,
            change_score REAL DEFAULT 0,
            prediction_error REAL DEFAULT 0
        )
    """,
        "DROP TABLE IF EXISTS cortex.vjepa_vectors",
    ),
    step(
        "CREATE INDEX IF NOT EXISTS idx_vjepa_camera_ts ON cortex.vjepa_vectors(camera_id, timestamp)"
    ),
    step(
        "CREATE INDEX IF NOT EXISTS idx_vjepa_vector ON cortex.vjepa_vectors USING hnsw (vector vector_cosine_ops)"
    ),
]
