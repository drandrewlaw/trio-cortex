# Schema Separation for trio-cortex

This document describes the current schema boundary between `trio-cortex` and `trio-frontend`.

## Overview

`trio-cortex` and `trio-frontend` share one PostgreSQL database, but each repo owns a separate DDL boundary.

The schema split is:

| Schema | Owner | Rule |
|---|---|---|
| `cortex` | `trio-cortex` | Cortex owns all DDL in this schema |
| `public` | `trio-frontend` | Cortex may use data there, but does not manage structure |

## Cortex-owned tables

Cortex-managed tables:

- `cortex.observations`
- `cortex.vjepa_vectors`
- `cortex.scene_history`
- `cortex.activity_patterns`
- `cortex.tracked_entities`
- `cortex.scene_profiles`
- `cortex.pipeline_state`
- `cortex.external_context`
- `cortex.stream_sessions`
- `cortex.cached_reports`

Compatibility views can also live in the `cortex` schema:

- `cortex.events`
- `cortex.metrics`

## Access to public tables

Shared `public` tables that cortex may read or write as data:

- `cameras`
- `chat_messages`
- `alert_rules`
- `alert_history`

Read-only `public` table:

- `api_keys`

`trio-frontend` remains the DDL owner for all of these `public` tables.

## Migration ownership

Cortex is responsible for schema changes in `cortex` only.

- Use `yoyo-migrations` for all `cortex.*` tables
- Runtime table creation is not used in `cortex/db.py` or `api/store.py`
- This repo does not run DDL for `public` tables
- Run migrations before starting cortex services

Current migration sequence:

```text
migrations/
  0001.create-cortex-schema
  0002.observations
  0003.vjepa-vectors
  0004.scene-history
  0005.knowledge-tables
  0006.pipeline-state
  0007.stream-sessions
  0008.cached-reports
  0009.compat-views
```

## Query and code rules

- Prefix all cortex-owned tables with `cortex.`
- Keep reads and writes to shared `public` tables unprefixed or explicitly `public.`
- Do not reintroduce runtime `CREATE TABLE IF NOT EXISTS` logic
- Do not recreate shared table DDL inside cortex startup code

Examples:

```sql
INSERT INTO cortex.observations (...);
SELECT * FROM cortex.vjepa_vectors WHERE camera_id = %s;
SELECT * FROM public.cameras WHERE enabled = 1;
SELECT * FROM public.api_keys WHERE key_hash = %s;
```

## Operational boundary

Cortex owns the structure of `cortex.*` tables and the data written there.

Frontend may read selected `cortex` tables, but schema changes for those tables should only happen in `trio-cortex`.
