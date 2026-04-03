# trio-cortex Database Schema

All cortex-managed tables live in the **`cortex`** schema. DDL is managed by yoyo-migrations.

Cortex also reads/writes several tables in the `public` schema — those are managed by trio-frontend.

## Migrations

### Prerequisites

```bash
pip install yoyo-migrations
```

### Configuration

Set `DATABASE_URL` in your environment (or `.env` file):

```bash
export DATABASE_URL=postgresql://user:pass@host:5432/dbname
```

This is the same environment variable used by the cortex application itself.

### Running Migrations

```bash
# Apply all pending migrations
./scripts/db_migrate.sh

# Rollback the last migration
./scripts/db_migrate.sh rollback
```

The script reads `DATABASE_URL`, converts it to yoyo's expected format, and runs `yoyo apply` (or `yoyo rollback`) against `migrations/`.

### Migration Files

Located in `migrations/`, ordered by number prefix:

| File | Tables |
|------|--------|
| 0001.create-cortex-schema.py | `CREATE SCHEMA cortex` |
| 0002.observations.py | `cortex.observations` + indexes |
| 0003.vjepa-vectors.py | `cortex.vjepa_vectors` + pgvector HNSW index |
| 0004.scene-history.py | `cortex.scene_history` |
| 0005.knowledge-tables.py | `cortex.activity_patterns`, `tracked_entities`, `scene_profiles` |
| 0006.pipeline-state.py | `cortex.pipeline_state`, `external_context` |
| 0007.stream-sessions.py | `cortex.stream_sessions` |
| 0008.cached-reports.py | `cortex.cached_reports` |
| 0009.compat-views.py | `cortex.events`, `cortex.metrics` (compatibility views) |

Each migration has a rollback step. yoyo tracks applied migrations in the `_yoyo_migration` table.

---

## cortex.observations

Unified event/scene/metric record. One VLM analysis = one row. Replaces the old `events` + `metrics` + `scene_history` pattern.

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT PK | e.g. "obs_xxxxxxxxxxxx" |
| timestamp | TIMESTAMPTZ NOT NULL | observation time |
| camera_id | TEXT NOT NULL | → public.cameras.id |
| description | TEXT DEFAULT '' | VLM natural language description |
| scene_type | TEXT DEFAULT '' | "residential street", "parking lot" |
| activity_level | TEXT DEFAULT '' | "quiet", "moderate", "busy" |
| people_count | INTEGER DEFAULT 0 | YOLO detection count |
| vehicle_count | INTEGER DEFAULT 0 | YOLO detection count |
| trigger_reason | TEXT DEFAULT '' | "vjepa_change(0.032)", "periodic" |
| vjepa_change_score | REAL DEFAULT 0 | V-JEPA change magnitude |
| severity | TEXT DEFAULT 'info' | "info", "low", "medium", "high", "critical" |
| frame_path | TEXT DEFAULT '' | relative path to JPEG snapshot |
| entities_json | JSONB DEFAULT '{}' | detected entities detail |
| context_json | JSONB DEFAULT '{}' | weather, location, time context |
| hour | INTEGER DEFAULT 0 | 0-23, derived for temporal queries |
| dow | INTEGER DEFAULT 0 | 0-6 (Mon-Sun), derived |
| session_id | TEXT | stream session that produced this |

**Indexes**: `(camera_id, timestamp)`, `(camera_id, hour, dow)`, `(severity, timestamp)`, GIN on `entities_json`

**Read by**: trio-frontend (event lists, summaries, reports, metrics, timeline, intelligence briefs)

## cortex.vjepa_vectors

Continuous V-JEPA scene encodings. Runs 10-50x more frequently than observations. Uses pgvector for similarity search.

| Column | Type | Notes |
|--------|------|-------|
| id | SERIAL PK | auto-increment |
| camera_id | TEXT NOT NULL | |
| timestamp | TIMESTAMPTZ NOT NULL | |
| vector | vector(768) NOT NULL | pgvector type, 768-dim float32 |
| anomaly_score | REAL DEFAULT 0 | deviation from baseline |
| change_score | REAL DEFAULT 0 | frame-to-frame delta |
| prediction_error | REAL DEFAULT 0 | deviation from EMA prediction |

**Indexes**: `(camera_id, timestamp)`, HNSW on `vector` (cosine distance)

**Requires**: `CREATE EXTENSION vector` (pgvector)

## cortex.scene_history

Scene state snapshots over time. Used for temporal pattern analysis.

| Column | Type | Notes |
|--------|------|-------|
| id | SERIAL PK | |
| camera_id | TEXT NOT NULL | |
| timestamp | TIMESTAMPTZ NOT NULL | |
| hour | INTEGER | 0-23 |
| dow | INTEGER | 0-6 |
| scene_type | TEXT | |
| activity_level | TEXT | |
| mood | TEXT | scene mood descriptor |
| people_count | INTEGER DEFAULT 0 | |
| vehicle_count | INTEGER DEFAULT 0 | |
| activities_json | JSONB DEFAULT '[]' | list of observed activities |
| weather | TEXT | weather condition |
| local_time | TEXT | local time string |

**Indexes**: `(camera_id, timestamp)`

## cortex.activity_patterns

Learned behavioral patterns per camera. Updated incrementally as new observations arrive.

| Column | Type | Notes |
|--------|------|-------|
| id | SERIAL PK | |
| camera_id | TEXT NOT NULL | |
| activity | TEXT NOT NULL | e.g. "walking", "parked", "delivery" |
| times_observed | INTEGER DEFAULT 1 | occurrence count |
| typical_hours_json | JSONB DEFAULT '[]' | hours this activity is common |
| typical_days_json | JSONB DEFAULT '[]' | days of week |
| first_seen | TIMESTAMPTZ | |
| last_seen | TIMESTAMPTZ | |

**Constraints**: UNIQUE(camera_id, activity)

**Read by**: trio-frontend (scene analysis display)

## cortex.tracked_entities

Persistent entity identity tracking across sessions. Entities are matched by appearance key.

| Column | Type | Notes |
|--------|------|-------|
| entity_id | TEXT PK | globally unique |
| camera_id | TEXT NOT NULL | |
| entity_type | TEXT | "vehicle", "person" |
| appearance_key | TEXT | "white_tesla_model_x_suv" |
| display_name | TEXT | "White Tesla Model X Suv" |
| user_label | TEXT | user-assigned label |
| times_seen | INTEGER DEFAULT 0 | |
| is_regular | INTEGER DEFAULT 0 | 1 if seen >= threshold |
| confidence | REAL DEFAULT 0 | matching confidence |
| first_seen | TIMESTAMPTZ | |
| last_seen | TIMESTAMPTZ | |
| spatial_cluster_json | JSONB DEFAULT '[0,0]' | typical position in frame |
| visit_timestamps_json | JSONB DEFAULT '[]' | last 50 visit timestamps |
| notes | TEXT DEFAULT '' | |

**Indexes**: `(camera_id)`

**Read by**: trio-frontend (entity queries, intelligence briefs)

## cortex.scene_profiles

Aggregated scene statistics per camera. Updated periodically by the synthesis layer.

| Column | Type | Notes |
|--------|------|-------|
| camera_id | TEXT PK | one profile per camera |
| dominant_scene_type | TEXT DEFAULT '' | majority-vote scene type |
| entity_type_counts_json | JSONB DEFAULT '{}' | {"vehicle": 45, "person": 120} |
| behavior_counts_json | JSONB DEFAULT '{}' | {"walking": 80, "parked": 45} |
| hourly_baselines_json | JSONB DEFAULT '{}' | per-hour mean/std baselines |
| total_observations | INTEGER DEFAULT 0 | |

## cortex.pipeline_state

Key-value store for persistent pipeline runtime state (familiarity scores, thresholds, etc.).

| Column | Type | Notes |
|--------|------|-------|
| camera_id | TEXT NOT NULL | PK part 1 |
| key | TEXT NOT NULL | PK part 2 — e.g. "vjepa_familiarity" |
| value_float | REAL | numeric values |
| value_text | TEXT | string values |
| updated_at | TIMESTAMPTZ DEFAULT NOW() | |

## cortex.external_context

External data feeds (weather, location metadata, etc.) cached per camera.

| Column | Type | Notes |
|--------|------|-------|
| camera_id | TEXT NOT NULL | PK part 1 |
| timestamp | TIMESTAMPTZ NOT NULL | PK part 2 |
| context_type | TEXT NOT NULL | PK part 3 — "weather", "location" |
| data_json | JSONB NOT NULL | fetched data |

## cortex.stream_sessions

Media stream session lifecycle management.

| Column | Type | Notes |
|--------|------|-------|
| session_id | TEXT PK | |
| provider_type | TEXT NOT NULL | "webrtc", "rtsp", "hls" |
| source_url | TEXT NOT NULL | stream source URL |
| state | TEXT NOT NULL | "connecting", "active", "draining", "closed" |
| created_at | TIMESTAMPTZ NOT NULL | |
| activated_at | TIMESTAMPTZ | when stream became active |
| closed_at | TIMESTAMPTZ | |
| metadata_json | JSONB DEFAULT '{}' | |
| error | TEXT | last error message |
| retry_count | INTEGER DEFAULT 0 | |

**Indexes**: `(state)`

## cortex.cached_reports

Cache for AI-generated reports to avoid re-generation.

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT PK | e.g. "rpt_xxxxxxxxxxxx" |
| report_type | TEXT NOT NULL | "daily", "trend" |
| camera_id | TEXT DEFAULT '' | empty = all cameras |
| date | TEXT NOT NULL | report date or date range key |
| report_text | TEXT NOT NULL | generated report content |
| metrics_json | JSONB DEFAULT '{}' | summary metrics |
| generated_at | TIMESTAMPTZ DEFAULT NOW() | |

## Compatibility Views

### cortex.events

Legacy view mapping observations to the old events format.

```sql
SELECT id, timestamp, camera_id, camera_id AS camera_name,
       description, frame_path,
       CASE WHEN severity IN ('high','critical') THEN 1 ELSE 0 END AS alert_triggered,
       entities_json::text AS metadata_json
FROM cortex.observations
```

### cortex.metrics

Legacy view mapping observations to the old metrics format.

```sql
SELECT id, timestamp, camera_id,
       'people_count' AS metric_type,
       people_count::real AS value,
       1.0::real AS confidence,
       id AS event_id,
       '{}'::text AS metadata_json
FROM cortex.observations WHERE people_count > 0
```

## Public Schema Tables (owned by trio-frontend)

Cortex reads/writes these tables but never modifies their structure:

| Table | Cortex Access | Usage |
|-------|--------------|-------|
| `cameras` | SELECT | read camera config for pipeline |
| `chat_messages` | INSERT, SELECT | chat router writes assistant responses |
| `alert_rules` | SELECT | alert evaluation reads rules |
| `alert_history` | INSERT, SELECT | alert evaluation writes triggered alerts |
| `api_keys` | SELECT | API auth verification (SHA-256 hash lookup, 120s TTL cache) |
