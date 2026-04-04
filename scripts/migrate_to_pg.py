"""Migrate all data from SQLite → PostgreSQL.

Usage:
    DATABASE_URL=postgresql://trio:trio123@localhost:5433/trio python scripts/migrate_to_pg.py

Migrates: observations, vjepa_vectors, tracked_entities, activity_patterns,
          scene_profiles, pipeline_state
"""

import os
import sqlite3
import numpy as np

DB_PATH = os.environ.get(
    "SQLITE_PATH",
    os.path.join(
        os.path.dirname(__file__), "..", "..", "trio-core", "data", "trio_console.db"
    ),
)
PG_URL = os.environ.get("DATABASE_URL", "postgresql://trio:trio123@localhost:5433/trio")


def migrate():
    import psycopg

    print(f"SQLite: {DB_PATH}")
    print(f"PG:     {PG_URL}")

    sq = sqlite3.connect(DB_PATH, timeout=30)
    pg = psycopg.connect(PG_URL, autocommit=False)
    cur = pg.cursor()

    # 1. Observations
    rows = sq.execute(
        "SELECT id, timestamp, camera_id, description, scene_type, activity_level, "
        "people_count, vehicle_count, trigger_reason, vjepa_change_score, severity, "
        "frame_path, entities_json, context_json, hour, dow FROM observations"
    ).fetchall()
    print(f"\nObservations: {len(rows)} rows")
    for r in rows:
        cur.execute(
            """INSERT INTO observations (id, timestamp, camera_id, description, scene_type, activity_level,
               people_count, vehicle_count, trigger_reason, vjepa_change_score, severity, frame_path,
               entities_json, context_json, hour, dow)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s)
               ON CONFLICT (id) DO NOTHING""",
            (
                r[0],
                r[1],
                r[2],
                r[3],
                r[4] or "",
                r[5] or "",
                r[6] or 0,
                r[7] or 0,
                r[8] or "",
                r[9] or 0,
                r[10] or "info",
                r[11] or "",
                r[12] or "{}",
                r[13] or "{}",
                r[14] or 0,
                r[15] or 0,
            ),
        )
    pg.commit()
    cur.execute("SELECT COUNT(*) FROM observations")
    print(f"  → PG observations: {cur.fetchone()[0]}")

    # 2. V-JEPA Vectors (BLOB → pgvector)
    rows = sq.execute(
        "SELECT camera_id, timestamp, vector, anomaly_score, change_score, prediction_error "
        "FROM vjepa_vectors ORDER BY id"
    ).fetchall()
    print(f"\nV-JEPA vectors: {len(rows)} rows")
    batch = []
    skipped = 0
    for r in rows:
        try:
            vec = np.frombuffer(r[2], dtype=np.float32)
            if len(vec) != 768:
                skipped += 1
                continue
            vec_list = vec.tolist()
            a_score = float(r[3]) if isinstance(r[3], (int, float)) else 0
            c_score = float(r[4]) if isinstance(r[4], (int, float)) else 0
            p_error = float(r[5]) if isinstance(r[5], (int, float)) else 0
            batch.append((r[0], r[1], str(vec_list), a_score, c_score, p_error))
        except Exception:
            skipped += 1
    if skipped:
        print(f"  (skipped {skipped} corrupt rows)")
    # Batch insert
    for i in range(0, len(batch), 500):
        chunk = batch[i : i + 500]
        for b in chunk:
            cur.execute(
                """INSERT INTO vjepa_vectors (camera_id, timestamp, vector, anomaly_score, change_score, prediction_error)
                   VALUES (%s, %s, %s::vector, %s, %s, %s)""",
                b,
            )
        pg.commit()
        print(f"  → inserted {min(i + 500, len(batch))}/{len(batch)}")
    cur.execute("SELECT COUNT(*) FROM vjepa_vectors")
    print(f"  → PG vjepa_vectors: {cur.fetchone()[0]}")

    # 3. Tracked Entities
    rows = sq.execute(
        "SELECT entity_id, camera_id, entity_type, appearance_key, display_name, user_label, "
        "times_seen, is_regular, confidence, first_seen, last_seen, "
        "spatial_cluster_json, visit_timestamps_json, notes FROM tracked_entities"
    ).fetchall()
    print(f"\nTracked entities: {len(rows)} rows")
    for r in rows:
        cur.execute(
            """INSERT INTO tracked_entities (entity_id, camera_id, entity_type, appearance_key, display_name,
               user_label, times_seen, is_regular, confidence, first_seen, last_seen,
               spatial_cluster_json, visit_timestamps_json, notes)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s)
               ON CONFLICT (entity_id) DO NOTHING""",
            (
                r[0],
                r[1],
                r[2],
                r[3],
                r[4],
                r[5] or "",
                r[6] or 0,
                r[7] or 0,
                r[8] or 0,
                r[9],
                r[10],
                r[11] or "[0,0]",
                r[12] or "[]",
                r[13] or "",
            ),
        )
    pg.commit()
    cur.execute("SELECT COUNT(*) FROM tracked_entities")
    print(f"  → PG tracked_entities: {cur.fetchone()[0]}")

    # 4. Activity Patterns
    rows = sq.execute(
        "SELECT camera_id, activity, times_observed, typical_hours_json, typical_days_json, "
        "first_seen, last_seen FROM activity_patterns"
    ).fetchall()
    print(f"\nActivity patterns: {len(rows)} rows")
    for r in rows:
        cur.execute(
            """INSERT INTO activity_patterns (camera_id, activity, times_observed, typical_hours_json,
               typical_days_json, first_seen, last_seen)
               VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s, %s)
               ON CONFLICT (camera_id, activity) DO NOTHING""",
            (r[0], r[1], r[2] or 1, r[3] or "[]", r[4] or "[]", r[5], r[6]),
        )
    pg.commit()
    cur.execute("SELECT COUNT(*) FROM activity_patterns")
    print(f"  → PG activity_patterns: {cur.fetchone()[0]}")

    # 5. Scene Profiles
    rows = sq.execute(
        "SELECT camera_id, entity_type_counts_json, behavior_counts_json, "
        "total_observations FROM scene_profiles"
    ).fetchall()
    print(f"\nScene profiles: {len(rows)} rows")
    for r in rows:
        cur.execute(
            """INSERT INTO scene_profiles (camera_id, entity_type_counts_json, behavior_counts_json,
               total_observations)
               VALUES (%s, %s::jsonb, %s::jsonb, %s)
               ON CONFLICT (camera_id) DO NOTHING""",
            (r[0], r[1] or "{}", r[2] or "{}", r[3] or 0),
        )
    pg.commit()
    cur.execute("SELECT COUNT(*) FROM scene_profiles")
    print(f"  → PG scene_profiles: {cur.fetchone()[0]}")

    # 6. Pipeline State
    rows = sq.execute(
        "SELECT camera_id, key, value_float, value_text, updated_at FROM pipeline_state"
    ).fetchall()
    print(f"\nPipeline state: {len(rows)} rows")
    for r in rows:
        cur.execute(
            """INSERT INTO pipeline_state (camera_id, key, value_float, value_text, updated_at)
               VALUES (%s, %s, %s, %s, %s)
               ON CONFLICT (camera_id, key) DO NOTHING""",
            (r[0], r[1], r[2], r[3], r[4] or "2026-01-01"),
        )
    pg.commit()
    cur.execute("SELECT COUNT(*) FROM pipeline_state")
    print(f"  → PG pipeline_state: {cur.fetchone()[0]}")

    # Summary
    print("\n" + "=" * 60)
    print("MIGRATION COMPLETE")
    cur.execute("SELECT COUNT(*) FROM observations")
    obs = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM vjepa_vectors")
    vecs = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM tracked_entities")
    ents = cur.fetchone()[0]
    print(f"  Observations: {obs}")
    print(f"  V-JEPA vectors: {vecs}")
    print(f"  Entities: {ents}")
    print("\nTo use PG, set:")
    print("  export DATABASE_URL=postgresql://trio:trio123@localhost:5433/trio")

    pg.close()
    sq.close()


if __name__ == "__main__":
    migrate()
