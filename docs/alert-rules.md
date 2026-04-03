# Alert Rules — End-to-End Architecture

## Overview

Alert Rules allow users to define natural-language conditions (e.g., "Alert if any person detected between 10pm and 6am"). When the pipeline detects an event matching a rule, notifications are sent via configured channels (Telegram, Slack, Email).

```
┌──────────────┐    ┌──────────────┐    ┌────────────────┐    ┌──────────────┐
│ trio-frontend │───►│  PostgreSQL  │◄───│  trio-cortex   │───►│ Notifications│
│ (CRUD rules) │    │ alert_rules  │    │ (evaluate +    │    │ TG / Slack / │
│              │    │ alert_history│    │  notify)       │    │ Email        │
└──────────────┘    └──────────────┘    └────────────────┘    └──────────────┘
```

## Data Flow

1. **User creates rule** — trio-frontend writes to `alert_rules` table in PG
2. **Pipeline stores event** — `pipeline_unified.py` `store()` saves observation
3. **Rule evaluation** — immediately after store, `_evaluate_alert_rules()` runs:
   - Loads enabled rules matching the camera (+ global rules where `camera_id IS NULL`)
   - Checks cooldown (skips if triggered within `cooldown_s` seconds)
   - Evaluates condition via two-tier matching (keyword → LLM)
   - Sends notifications to configured channels
   - Records trigger in `alert_history` table
4. **User views history** — frontend reads `alert_history` via API

## Database Tables

### `alert_rules`

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT PK | `rule_xxxxxxxxxxxx` |
| name | TEXT | User-defined rule name |
| camera_id | TEXT | NULL = applies to all cameras |
| condition | TEXT | Natural language condition |
| channels | JSONB | `["telegram", "slack", "email"]` |
| cooldown_s | INT | Min seconds between triggers (default 60) |
| enabled | INT | 1 = active, 0 = disabled |
| created_at | TIMESTAMPTZ | |

### `alert_history`

| Column | Type | Notes |
|--------|------|-------|
| id | TEXT PK | `ah_xxxxxxxxxxxx` |
| rule_id | TEXT | → alert_rules.id |
| event_id | TEXT | → observations.id |
| triggered_at | TIMESTAMPTZ | |
| channel | TEXT | "telegram" / "slack" / "email" |
| status | TEXT | "sent" / "failed" / "skipped" |

## Rule Evaluation Engine

**File:** `cortex/rule_evaluator.py`

Two-tier strategy for evaluating natural-language conditions:

### Tier 1: Keyword Matching (fast, ~0ms)

Extracts meaningful keywords from the condition after removing stopwords. If ALL keywords match the event description → **MATCH**. If NO keywords match → **NO MATCH**. Partial matches fall through to Tier 2.

Example:
- Condition: `"Alert if any person detected between 10pm and 6am"`
- Keywords extracted: `["person"]`
- Event: `"A person walking along the sidewalk"` → keyword "person" found → **MATCH**

### Tier 2: LLM Semantic Matching (slower, ~1-5s)

Uses the same OpenAI-compatible API configured for VLM (`VLM_API_BASE`, `VLM_API_KEY`, `VLM_MODEL`). Sends a text-only prompt asking the model to answer YES/NO whether the event matches the condition.

Falls back to NO MATCH if the LLM is unavailable.

## Notification Channels

**File:** `cortex/notifier.py`

### Configuration

Config is stored in the PG `notification_channels` table, set via the frontend Settings page. Cached for 60 seconds in the pipeline process.

### `notification_channels` Table (PG)

| Column | Type | Notes |
|--------|------|-------|
| tenant | TEXT | Tenant ID (composite PK) |
| channel | TEXT | "telegram" / "slack" / "email" (composite PK) |
| config | JSONB | Channel-specific key-value config |
| enabled | BOOLEAN | Whether this channel is active |
| updated_at | TIMESTAMPTZ | Last modified |

Config JSONB structure per channel:

- **Telegram:** `{"bot_token": "...", "chat_id": "..."}`
- **Slack:** `{"webhook_url": "..."}`
- **Email:** `{"smtp_to": "recipient@example.com"}`

### Telegram

| Config Key | Description |
|------------|-------------|
| `bot_token` | Bot token from @BotFather |
| `chat_id` | Target chat/group ID |

Sends alert text + event snapshot image (JPEG) via Bot API.

### Slack

| Config Key | Description |
|------------|-------------|
| `webhook_url` | Incoming webhook URL |

Sends plain-text alert via webhook POST.

### Email

Recipient is set by the user in Settings; sending is handled by [Resend](https://resend.com).

| Source | Key | Description |
|--------|-----|-------------|
| PG (user) | `smtp_to` | Recipient email address |
| Env var (deploy) | `RESEND_API_KEY` | Resend API key |
| Env var (deploy) | `RESEND_FROM` | Sender address (default: `Trio Alerts <notifications@trio.dev>`) |

Sends plain-text email via Resend REST API.

### Frontend Settings Page

Users configure notification channels in **Settings > Notification Channels** (`trio-frontend/src/app/settings/page.tsx`). Each channel has:
- Enable/disable toggle
- Channel-specific input fields (token, webhook URL, SMTP config)
- Save button (writes to `notification_channels` table via `/api/settings/notifications`)

### Behavior When Not Configured

If a rule specifies a channel that isn't configured in PG, the notification is **skipped** (not failed) and recorded in `alert_history` with `status = "skipped"`. The pipeline continues without error.

## Integration Point

**File:** `pipeline_unified.py`

The `_evaluate_alert_rules()` method is called at the end of `store()`, after the observation is successfully written. It is wrapped in a `try/except` to ensure rule evaluation errors never crash the pipeline.

```python
# In store() — after observation write:
try:
    self._evaluate_alert_rules(eid, desc, jpeg)
except Exception as e:
    logger.warning("Alert rule evaluation error (non-fatal): %s", e)
```

## Key Files

| File | Purpose |
|------|---------|
| `cortex/rule_evaluator.py` | Two-tier condition evaluation (keyword + LLM) |
| `cortex/notifier.py` | Telegram / Slack / Email notification sending (PG + env var config) |
| `cortex/db.py` | `list_enabled_alert_rules()`, `insert_alert_history()`, `get_recent_alert_count()` |
| `pipeline_unified.py` | `_evaluate_alert_rules()` — orchestrates evaluation + notification |
| `api/routers/alerts.py` | REST API for rule CRUD + history |
| `api/store.py` | Async EventStore for API layer (table creation, async queries) |
| `trio-frontend/src/app/settings/page.tsx` | Settings UI with notification channel config forms |
| `trio-frontend/src/app/api/settings/notifications/route.ts` | API route for notification config CRUD |
| `trio-frontend/src/lib/cortex-db.ts` | `getNotificationChannels()`, `upsertNotificationChannel()` |

## Example

1. User creates rule via frontend:
   - Name: "After-Hours Access"
   - Device: "Gate A" (camera_id: `cam_gate_a`)
   - Condition: "Alert if any person detected between 10pm and 6am"
   - Channels: Telegram

2. At 11:30 PM, pipeline detects a person on Gate A camera.

3. `_evaluate_alert_rules()` runs:
   - Loads rule "After-Hours Access" (matches `cam_gate_a`)
   - Cooldown check: no recent triggers → proceed
   - Keyword match: "person" found in event description → **MATCH**
   - Sends Telegram notification with event snapshot
   - Records in `alert_history`: status = "sent"

4. Another person detected 20 seconds later:
   - Cooldown check: triggered 20s ago, cooldown is 60s → **SKIPPED**

Note: Time-based conditions (e.g., "between 10pm and 6am") rely on the LLM tier for accurate evaluation. The keyword tier will match on "person" alone — to enforce time constraints, ensure the VLM API is configured.
