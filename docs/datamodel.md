# trio-cortex Data Model PRD

## 1. Architecture

**Perception → Knowledge → Action**, mapped to CoALA memory taxonomy.

```
PERCEPTION                       KNOWLEDGE                    ACTION
(Episodic Memory)                (Semantic Memory)            (Procedural Memory)

┌─────────────────────────┐     ┌──────────────────────┐    ┌──────────────────┐
│ Observation  Repr.      │     │ Identity  (who/what)  │    │ Rules (proc.mem) │
│                         │     │ Pattern   (what's     │    │ Predictions      │
│ observations  vjepa_    │ ──► │            normal)    │──► │                  │
│               vectors   │     │ Profile   (place      │    │ deviation from   │
│                         │     │            character) │    │ prediction       │
│ context_sources         │     │ Spatial   (zones)     │    │ → alerts         │
│ (external enrichment)   │     │ Relations (links)     │    │ → reports        │
└─────────────────────────┘     └──────────────────────┘    │ → digests        │
                                                            └──────────────────┘
Working Memory: pipeline runtime (frames, EMA vectors) — not persisted
```

| CoALA Memory | Maps To | Persisted? |
|--------------|---------|------------|
| Working | Pipeline runtime (current frames, YOLO counts, V-JEPA EMA) | No |
| Episodic | `observations` + `vjepa_vectors` (time-series events) | Yes |
| Semantic | `tracked_entities` + `activity_patterns` + `scene_profiles` | Yes |
| Procedural | `action_rules` (user-defined + system-learned) | Yes |

---

## 2. Schema

### 2.1 PERCEPTION — Episodic Memory

#### `observations` (NEW — merges `events` + `metrics` + `scene_history`)

One VLM analysis = one row.

| Column | Type | Source | Notes |
|--------|------|--------|-------|
| id | TEXT PK | generated | `obs_xxxxxxxxxxxx` |
| timestamp | TEXT NOT NULL | clock | ISO 8601 UTC |
| camera_id | TEXT NOT NULL FK | pipeline | → cameras.id |
| pipeline_id | TEXT | pipeline | → pipelines.id (future: multi-cam) |
| description | TEXT | VLM | Natural language |
| scene_type | TEXT | VLM | "residential street" |
| activity_level | TEXT | VLM | "quiet" / "busy" |
| people_count | INT | YOLO | Was in `metrics.value` |
| vehicle_count | INT | YOLO | Was in `scene_history` |
| trigger_reason | TEXT | pipeline | "vjepa_change(0.032)" |
| vjepa_change_score | REAL | V-JEPA | Change magnitude |
| vjepa_vector_id | INT FK | V-JEPA | → vjepa_vectors.id (which vector triggered this) |
| severity | TEXT | synthesis | "info" / "high" / "critical" |
| frame_path | TEXT | pipeline | JPEG path |
| entities_json | TEXT | VLM+tracker | `{persons:[], vehicles:[], tracked:[]}` |
| context_json | TEXT | external | `{"weather":"sunny 72F"}` |
| hour | INT | derived | 0-23 for temporal queries |
| dow | INT | derived | 0-6 for temporal queries |

**Indexes:** `(camera_id, timestamp)`, `(camera_id, hour, dow)`, `(severity, timestamp)`

**Replaces:** `events` + `metrics` + `scene_history` (3 tables → 1)

#### `vjepa_vectors` (unchanged)

Continuous scene encoding heartbeat. Runs 10x-50x more frequently than observations.

| Column | Type | Notes |
|--------|------|-------|
| id | INT PK | auto-increment |
| camera_id | TEXT NOT NULL | |
| timestamp | TEXT NOT NULL | |
| vector | BLOB | 768-dim float32, 3KB |
| anomaly_score | REAL | deviation from baseline |
| change_score | REAL | frame-to-frame delta |
| prediction_error | REAL | deviation from EMA |

**Indexes:** `(camera_id, timestamp)`

**Future (PG):** `vector` → pgvector `vector(768)`, HNSW index, `<=>` cosine queries.

#### `context_sources` (NEW)

External data feeds per camera. One camera can have multiple sources.

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT PK | |
| camera_id | TEXT NOT NULL FK | one camera → many sources |
| source_type | TEXT | "weather" / "traffic" / "flight_schedule" / "events_calendar" |
| source_config_json | TEXT | API endpoint, auth, params |
| latest_data_json | TEXT | most recent fetched data |
| last_refreshed | TEXT | |
| refresh_interval_s | INT | how often to poll |

### 2.2 KNOWLEDGE — Semantic Memory

#### `tracked_entities` (evolve for cross-camera)

| Column | Type | Notes |
|--------|------|-------|
| entity_id | TEXT PK | globally unique (not per-camera) |
| entity_type | TEXT | "vehicle" / "person" |
| appearance_key | TEXT | "white_tesla_model_x_suv" |
| display_name | TEXT | "White Tesla Model X Suv" |
| user_label | TEXT | "My Car" (user-assigned) |
| is_regular | INT | 1 if seen >= 5 times |
| confidence | REAL | |
| first_seen | TEXT | |
| last_seen | TEXT | |
| notes | TEXT | |

**Cross-camera support:** Entity sightings move to a child table:

#### `entity_sightings` (NEW)

| Column | Type | Notes |
|--------|------|-------|
| id | INT PK | auto-increment |
| entity_id | TEXT FK | → tracked_entities.entity_id |
| camera_id | TEXT FK | which camera saw it |
| timestamp | TEXT | when |
| spatial_x | REAL | position in frame |
| spatial_y | REAL | position in frame |
| observation_id | TEXT FK | → observations.id (optional) |

Enables: "Tesla seen on cam_entrance at 8:01, cam_parking at 8:04" = same entity, two cameras.

**Indexes:** `(entity_id, timestamp)`, `(camera_id, timestamp)`

#### `activity_patterns` (unchanged)

| Column | Type | Notes |
|--------|------|-------|
| id | INT PK | |
| camera_id | TEXT | |
| activity | TEXT | UNIQUE(camera_id, activity) |
| times_observed | INT | |
| typical_hours_json | TEXT | [8,9,17,18] |
| typical_days_json | TEXT | [0,1,2,3,4] |
| first_seen / last_seen | TEXT | |

#### `scene_profiles` (absorbs `baselines`)

| Column | Type | Notes |
|--------|------|-------|
| camera_id | TEXT PK | |
| dominant_scene_type | TEXT | majority-vote locked |
| entity_type_counts_json | TEXT | {"vehicle":45, "person":120} |
| behavior_counts_json | TEXT | {"walking":80, "parked":45} |
| hourly_baselines_json | TEXT | per-hour mean/std (absorbs `baselines` table) |
| total_observations | INT | |

### 2.3 ACTION — Procedural Memory

#### `action_rules` (NEW — merges `alert_rules`)

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT PK | |
| camera_id | TEXT | NULL = global rule |
| rule_type | TEXT | "alert" / "report" / "digest" / "prompt_strategy" |
| condition | TEXT | trigger condition expression |
| action | TEXT | what to do |
| learned | INT | 0 = user-configured, 1 = system-learned |
| confidence | REAL | for learned rules |
| enabled | INT | |
| created_at | TEXT | |

**User input channels:**
- Ask Trio chat: "notify me if unknown vehicle stays >10 min" → creates rule
- Settings panel: visual rule builder (existing alerts page)
- System-learned: pipeline detects pattern → creates rule with `learned=1`, user can review

#### `predictions` (FUTURE)

| Column | Type | Notes |
|--------|------|-------|
| id | INT PK | |
| camera_id | TEXT | |
| timestamp | TEXT | when prediction was made |
| prediction_type | TEXT | "crowd_trend" / "vehicle_arrival" |
| predicted_value | TEXT | what we expect |
| actual_value | TEXT | what happened (backfilled) |
| error | REAL | |
| horizon_minutes | INT | how far ahead |

### 2.4 CONFIG

#### `cameras` (add pipeline_id)

Existing table + new column:

| New Column | Type | Notes |
|------------|------|-------|
| pipeline_id | TEXT FK | → pipelines.id |

#### `pipelines` (NEW)

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT PK | "pipeline_mall_security" |
| name | TEXT | "Mall Security" |
| config_json | TEXT | pipeline-level settings |
| created_at | TEXT | |

#### `pipeline_state` (unchanged)

Key-value store for runtime state (vjepa_familiarity, etc.)

---

## 3. Performance Analysis

### Hot Tables at Scale

Assumption: 100 cameras, 4 observations/hour/camera avg, V-JEPA every 2 min.

| Table | Writes/hour | Rows/month | Size/month | Hot? |
|-------|-------------|------------|------------|------|
| `observations` | 400 | 288K | ~200MB | **HOT** — every VLM call |
| `vjepa_vectors` | 3,000 | 2.2M | **6.5GB** | **HOTTEST** — 3KB/row, continuous |
| `entity_sightings` | 800 | 576K | ~100MB | **HOT** — every entity match |
| `tracked_entities` | 20 | ~5K total | <1MB | Cold — grows slowly |
| `activity_patterns` | 100 | ~10K total | <1MB | Cold |
| `context_sources` | 200 | ~50 total | <1MB | Cold — only latest_data updates |
| `action_rules` | <1 | ~100 total | <1MB | Cold |

### Bottlenecks

1. **`vjepa_vectors`** — 6.5GB/month of BLOBs. At 100 cameras this is the #1 storage concern.
   - Mitigation: retention policy (keep last 7 days raw, downsample older to 1/hour)
   - PG: partition by camera_id + month, auto-drop old partitions

2. **`observations`** — write-heavy but each row is small (~2KB). SQLite handles 400 writes/hr fine.
   - PG: partition by (camera_id, date), index on (camera_id, timestamp)

3. **`entity_sightings`** — grows with entity diversity. Cross-camera queries (`WHERE entity_id = X ORDER BY timestamp`) need the right index.

4. **SQLite concurrent writes** — with 100 cameras all writing to one DB file, WAL mode handles concurrent reads but writes are serialized. This is the **SQLite ceiling** — at ~50 cameras, write contention becomes noticeable.

### SQLite Limits

| Cameras | Writes/sec | SQLite WAL | Verdict |
|---------|-----------|------------|---------|
| 4 | ~1 | Fine | Current state |
| 10 | ~3 | Fine | |
| 30 | ~8 | Marginal | Write latency spikes |
| 50+ | ~15+ | **Bottleneck** | Migrate to PG |

### When to Migrate to PostgreSQL

**Trigger: 20+ cameras or production multi-tenant deployment.**

SQLite is correct for now (4 cameras, single machine). Migrate when:
- Camera count > 20 (write contention)
- Multi-machine deployment needed (SQLite = single file)
- pgvector similarity search needed at scale
- Multi-tenant isolation requires row-level security

Migration is low-risk because:
- TrioDB abstraction layer already exists — change connection layer, not callers
- All queries use parameterized SQL — portable to PG
- Schema is simple (no SQLite-specific features except BLOB for vectors)

---

## 4. Implementation Plan

### Phase 1: Create `observations` table (non-breaking)

**Strategy:** Write to BOTH old and new tables during transition.

1. Add `observations` table schema to `TrioDB._ensure_tables()`
2. Add `TrioDB.save_observation()` method — single write replacing 3 writes
3. In `pipeline_unified.py`, call `save_observation()` alongside existing `store()` + Layer 3b writes (dual-write)
4. Add `TrioDB.get_observations()` for API reads
5. Update intelligence API endpoints to read from `observations` (with fallback to old tables)
6. Verify data parity for 24 hours
7. Remove old write paths (`store()` aiosqlite, Layer 3b scene_history)
8. Drop `events`, `metrics`, `scene_history` tables (keep backup)

**Risk:** Low — dual-write means old code keeps working.
**Duration:** 1-2 sessions.

### Phase 2: Entity cross-camera support

1. Add `entity_sightings` table
2. Migrate `tracked_entities.visit_timestamps_json` → `entity_sightings` rows
3. Remove `camera_id` as scope from entity matching (match globally by appearance_key)
4. Update entity tracker to write sightings
5. Add `pipelines` table, `cameras.pipeline_id`

**Risk:** Medium — entity matching logic changes.
**Duration:** 1-2 sessions.

### Phase 3: Action layer

1. Create `action_rules` table (absorb existing `alert_rules`)
2. Add system-learned rule creation in synthesis layer
3. Add chat-to-rule pipeline ("notify me if…" → action_rule)
4. Add `context_sources` table + context fetching in pipeline

**Risk:** Low — additive, no existing code breaks.
**Duration:** 1 session.

### Phase 4: PostgreSQL migration

1. Set up PG + pgvector
2. Port TrioDB connection layer (sync → asyncpg)
3. Migrate data
4. Enable pgvector similarity search
5. Add table partitioning for observations + vjepa_vectors

**Trigger:** 20+ cameras or production deployment.

---

## 5. Table Summary

| # | Table | Layer | Status | Replaces |
|---|-------|-------|--------|----------|
| 1 | `observations` | Perception | **NEW** | events + metrics + scene_history |
| 2 | `vjepa_vectors` | Perception | unchanged | |
| 3 | `context_sources` | Perception | **NEW** | external_context |
| 4 | `tracked_entities` | Knowledge | evolve (global entity_id) | |
| 5 | `entity_sightings` | Knowledge | **NEW** | tracked_entities.visit_timestamps |
| 6 | `activity_patterns` | Knowledge | unchanged | |
| 7 | `scene_profiles` | Knowledge | evolve (absorb baselines) | baselines |
| 8 | `action_rules` | Action | **NEW** | alert_rules |
| 9 | `predictions` | Action | **FUTURE** | |
| 10 | `cameras` | Config | evolve (add pipeline_id) | |
| 11 | `pipelines` | Config | **NEW** | |
| 12 | `pipeline_state` | Config | unchanged | |
| 13 | `chat_messages` | App | unchanged | |
| 14 | `cached_reports` | App | unchanged | |

**Deleted:** `events`, `metrics`, `scene_history`, `baselines`, `alert_rules`, `alert_history`, `external_context` (7 tables removed)

**Net:** 15 tables → 14 tables, but 0 redundancy, clean separation.

---

## Appendix A: Design Rationale

### Why merge events + metrics + scene_history?

- `events` and `metrics` are 1:1 (6687:6687 rows). `metrics` only stores `people_count` which is already in `events.metadata_json`.
- `events.metadata_json` and `scene_history` overlap 80%: both store scene_type, people_count, vehicle_count.
- One VLM analysis produces one logical observation. Three tables = three writes of the same data.
- Pipeline uses two different write methods (aiosqlite async for events/metrics, TrioDB sync for scene_history) to the same DB file.

### Why explicit Knowledge vs implicit (SOTA approach)?

All SOTA world models (DreamerV3, GAIA-1, Cosmos) encode knowledge implicitly in model weights. trio-cortex maintains explicit, queryable knowledge because:
- Surveillance/analytics users need to ASK questions: "who is a regular?", "when is it busiest?"
- Implicit knowledge cannot be inspected, corrected, or explained
- Entity identity requires persistent state across sessions (model weights don't update at inference time)
- Regulatory/compliance may require explainable decisions

### Why Perception = Observation + Representation?

V-JEPA and VLM both perceive, but differently:
- V-JEPA: continuous, cheap (1.2s), produces dense vectors, good at "did something change?"
- VLM: on-demand, expensive (17s), produces semantic descriptions, good at "what specifically?"
- V-JEPA gates VLM: only invoke VLM when V-JEPA detects change. 10:1 ratio saves 90% of VLM cost.

### Why Action = prediction deviation?

In JEPA robotics, the actor minimizes `||predicted_z - goal_z||`. In surveillance:
- `predicted_z` = what Knowledge says should happen ("quiet at 8AM, 2 people")
- `actual_z` = what Perception sees ("busy at 8AM, 15 people")
- `deviation` = the delta drives action type (high → alert, medium → insight, low → digest)

This is the same mechanism — prediction error drives behavior — adapted from physical action to information action.

## Appendix B: SOTA World Model State Structures

| System | Observation Buffer | Latent State | Knowledge | Prediction |
|--------|-------------------|--------------|-----------|------------|
| DreamerV3 | Replay buffer 5M steps | RSSM: deter(4096) + stoch(32x32) | GRU weights (implicit) | Prior network imagination |
| GAIA-1 | 26 frames x 610 tokens | None (tokens = state) | Transformer weights | Next-token autoregressive |
| DIAMOND | N-frame pixel window | None (pixel-space) | UNet weights | Iterative denoising |
| V-JEPA 2.1 | 16-frame clips | 16x16x1408 patches | Frozen encoder | Predictor (z,a,s)→z_{t+1} |
| Cosmos | 49-121 frames tokenized | 16 floats/token | Transformer weights | Next-token or denoising |
| **trio-cortex** | `observations` | `vjepa_vectors` 768-dim | **EXPLICIT** entities+patterns+profiles | Future: `predictions` |
