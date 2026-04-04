"""Create compatibility views: cortex.events, cortex.metrics"""

from yoyo import step

steps = [
    step(
        """
        CREATE OR REPLACE VIEW cortex.events AS
            SELECT id, timestamp, camera_id, camera_id AS camera_name,
                   description, frame_path,
                   CASE WHEN severity IN ('high','critical') THEN 1 ELSE 0 END AS alert_triggered,
                   entities_json::text AS metadata_json
            FROM cortex.observations
    """,
        "DROP VIEW IF EXISTS cortex.events",
    ),
    step(
        """
        CREATE OR REPLACE VIEW cortex.metrics AS
            SELECT id, timestamp, camera_id,
                   'people_count' AS metric_type,
                   people_count::real AS value,
                   1.0::real AS confidence,
                   id AS event_id,
                   '{}'::text AS metadata_json
            FROM cortex.observations WHERE people_count > 0
    """,
        "DROP VIEW IF EXISTS cortex.metrics",
    ),
]
