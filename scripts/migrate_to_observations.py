"""Migrate events + scene_history into the unified observations table.

Usage:
    python scripts/migrate_to_observations.py [db_path]

Default db_path: ../trio-core/data/trio_console.db (relative to trio-cortex/)
"""

import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

# ── Default DB path ──────────────────────────────────────────────────────────
_SCRIPT_DIR = Path(__file__).resolve().parent
_DEFAULT_DB = str(_SCRIPT_DIR.parent.parent / "trio-core" / "data" / "trio_console.db")

CREATE_OBSERVATIONS = """
CREATE TABLE IF NOT EXISTS observations (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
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
    entities_json TEXT DEFAULT '{}',
    context_json TEXT DEFAULT '{}',
    hour INTEGER DEFAULT 0,
    dow INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_obs_camera_ts ON observations(camera_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_obs_camera_hour ON observations(camera_id, hour, dow);
CREATE INDEX IF NOT EXISTS idx_obs_severity ON observations(severity, timestamp);
"""


def _parse_json(raw: str | None) -> dict:
    """Safely parse a JSON string, returning {} on failure."""
    if not raw:
        return {}
    try:
        val = json.loads(raw)
        return val if isinstance(val, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def _extract_hour_dow(ts: str) -> tuple[int, int]:
    """Extract hour (0-23) and day-of-week (0=Mon..6=Sun) from an ISO timestamp."""
    dt = _parse_ts(ts)
    return (dt.hour, dt.weekday()) if dt else (0, 0)


def _build_entities_json(meta: dict) -> str:
    """Build entities_json from event metadata."""
    entities = {}
    # Collect person-related fields
    persons = []
    if "yolo_people" in meta:
        try:
            persons = [{"type": "person"}] * int(meta.get("yolo_people", 0))
        except (ValueError, TypeError):
            pass
    if "persons" in meta:
        persons = meta["persons"] if isinstance(meta["persons"], list) else []
    if persons:
        entities["persons"] = persons

    # Collect vehicle-related fields
    vehicles = []
    if "vehicles" in meta:
        vehicles = meta["vehicles"] if isinstance(meta["vehicles"], list) else []
    if vehicles:
        entities["vehicles"] = vehicles

    return json.dumps(entities)


def migrate(db_path: str) -> None:
    """Run the migration."""
    print(f"Opening database: {db_path}")
    conn = sqlite3.connect(db_path, timeout=30)
    try:
        _do_migrate(conn)
    finally:
        conn.close()


def _do_migrate(conn: sqlite3.Connection) -> None:
    """Internal migration logic."""
    conn.execute("PRAGMA journal_mode=WAL")

    # 1. Create observations table
    conn.executescript(CREATE_OBSERVATIONS)
    print("observations table ready.")

    # 2. Check source tables exist
    tables = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }

    if "events" not in tables:
        print("ERROR: 'events' table not found. Nothing to migrate.")
        return

    has_scene_history = "scene_history" in tables

    # 3. Load scene_history into a lookup structure: (camera_id) -> sorted list of (ts_str, row_dict)
    scene_lookup: dict[str, list[tuple[str, dict]]] = {}
    if has_scene_history:
        print("Loading scene_history...")
        rows = conn.execute(
            "SELECT camera_id, timestamp, hour, dow, scene_type, activity_level, "
            "people_count, vehicle_count, weather FROM scene_history ORDER BY timestamp"
        ).fetchall()
        for r in rows:
            cam = r[0]
            entry = {
                "timestamp": r[1],
                "hour": r[2],
                "dow": r[3],
                "scene_type": r[4] or "",
                "activity_level": r[5] or "",
                "people_count": r[6] or 0,
                "vehicle_count": r[7] or 0,
                "weather": r[8] or "",
            }
            scene_lookup.setdefault(cam, []).append((r[1], entry))
        print(
            f"  Loaded {sum(len(v) for v in scene_lookup.values())} scene_history rows."
        )
    else:
        print("No scene_history table found — will use event metadata only.")

    # 4. Iterate events
    cursor = conn.execute(
        "SELECT id, timestamp, camera_id, description, frame_path, metadata_json "
        "FROM events ORDER BY timestamp"
    )
    inserted = 0

    while True:
        batch = cursor.fetchmany(500)
        if not batch:
            break

        rows_to_insert = []
        for row in batch:
            evt_id, evt_ts, cam_id, description, frame_path, meta_raw = row
            meta = _parse_json(meta_raw)

            # Find closest scene_history match within 5 seconds
            scene = None
            if cam_id in scene_lookup:
                scene = _find_closest_scene(evt_ts, scene_lookup[cam_id])

            # Resolve fields: prefer scene_history, fall back to event metadata
            if scene:
                scene_type = scene["scene_type"]
                activity_level = scene["activity_level"]
                people_count = scene["people_count"]
                vehicle_count = scene["vehicle_count"]
                hour = (
                    scene["hour"]
                    if scene["hour"] is not None
                    else _extract_hour_dow(evt_ts)[0]
                )
                dow = (
                    scene["dow"]
                    if scene["dow"] is not None
                    else _extract_hour_dow(evt_ts)[1]
                )
                context_json = json.dumps(
                    {"weather": scene["weather"]} if scene["weather"] else {}
                )
            else:
                scene_type = meta.get("scene_type", "")
                activity_level = meta.get("activity_level", "")
                try:
                    people_count = int(meta.get("yolo_people", 0))
                except (ValueError, TypeError):
                    people_count = 0
                vehicle_count = 0
                hour, dow = _extract_hour_dow(evt_ts)
                context_json = "{}"

            trigger_reason = meta.get("_trigger", "")
            try:
                vjepa_score = float(meta.get("_vjepa_score", 0) or 0)
            except (ValueError, TypeError):
                vjepa_score = 0.0
            severity = meta.get("severity", "info")
            entities_json = _build_entities_json(meta)

            rows_to_insert.append(
                (
                    evt_id,
                    evt_ts,
                    cam_id,
                    description or "",
                    scene_type,
                    activity_level,
                    people_count,
                    vehicle_count,
                    trigger_reason,
                    vjepa_score,
                    severity,
                    frame_path or "",
                    entities_json,
                    context_json,
                    hour,
                    dow,
                )
            )

        # Bulk insert with INSERT OR IGNORE for duplicate protection
        conn.executemany(
            """INSERT OR IGNORE INTO observations
               (id, timestamp, camera_id, description,
                scene_type, activity_level, people_count, vehicle_count,
                trigger_reason, vjepa_change_score, severity,
                frame_path, entities_json, context_json,
                hour, dow)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            rows_to_insert,
        )
        conn.commit()

        batch_inserted = len(rows_to_insert)
        inserted += batch_inserted
        if inserted % 500 == 0 or len(batch) < 500:
            print(f"  Progress: {inserted} rows migrated...")

    # 5. Final count
    total = conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
    print("\nMigration complete.")
    print(f"  Events processed: {inserted}")
    print(f"  Total observations in table: {total}")


def _find_closest_scene(evt_ts: str, scenes: list[tuple[str, dict]]) -> dict | None:
    """Find the scene_history entry closest to evt_ts within 5 seconds.

    Uses binary search for efficiency. `scenes` must be sorted by timestamp.
    """
    if not scenes:
        return None

    evt_dt = _parse_ts(evt_ts)
    if evt_dt is None:
        return None

    # Binary search for insertion point
    lo, hi = 0, len(scenes) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        mid_dt = _parse_ts(scenes[mid][0])
        if mid_dt is None:
            lo = mid + 1
            continue
        if mid_dt < evt_dt:
            lo = mid + 1
        else:
            hi = mid - 1

    # Check candidates around the insertion point
    best = None
    best_diff = 6.0  # > 5 second threshold
    for idx in range(max(0, lo - 1), min(len(scenes), lo + 2)):
        s_dt = _parse_ts(scenes[idx][0])
        if s_dt is None:
            continue
        diff = abs((evt_dt - s_dt).total_seconds())
        if diff < best_diff:
            best_diff = diff
            best = scenes[idx][1]

    return best if best_diff <= 5.0 else None


def _parse_ts(ts: str) -> datetime | None:
    """Parse an ISO-ish timestamp string into a naive datetime (for safe comparison)."""
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt.replace(tzinfo=None)  # strip tz for consistent comparison
    except (ValueError, TypeError):
        pass
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(ts, fmt)
        except ValueError:
            continue
    return None


if __name__ == "__main__":
    db = sys.argv[1] if len(sys.argv) > 1 else _DEFAULT_DB

    if not Path(db).exists():
        print(f"ERROR: Database not found at {db}")
        print(f"Usage: python {sys.argv[0]} [db_path]")
        sys.exit(1)

    try:
        migrate(db)
    except KeyboardInterrupt:
        print("\nMigration interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR: Migration failed: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
