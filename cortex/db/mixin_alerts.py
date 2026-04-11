from __future__ import annotations

import uuid

from cortex.db.base import TrioDBBase


class AlertsMixin(TrioDBBase):
    # ── Alert Rules (sync, for pipeline use) ─────────────────────────────

    def list_enabled_alert_rules(self, camera_id: str | None = None) -> list[dict]:
        """Get enabled alert rules matching a camera (or global rules with camera_id IS NULL)."""
        if camera_id:
            cur = self._execute(
                "SELECT id, name, camera_id, condition, channels, cooldown_s "
                "FROM alert_rules WHERE enabled = true AND (camera_id IS NULL OR camera_id = ?)",
                (camera_id,),
            )
        else:
            cur = self._execute(
                "SELECT id, name, camera_id, condition, channels, cooldown_s "
                "FROM alert_rules WHERE enabled = true"
            )
        rows = cur.fetchall()
        self._finish_read(cur)
        result = []
        for r in rows:
            channels = r[4]
            if isinstance(channels, str):
                channels = self._json_load(channels, [])
            elif channels is None:
                channels = []
            result.append(
                {
                    "id": r[0],
                    "name": r[1],
                    "camera_id": r[2],
                    "condition": r[3],
                    "channels": channels,
                    "cooldown_s": r[5] or 60,
                }
            )
        return result

    def insert_alert_history(
        self, rule_id: str, event_id: str, channel: str, status: str = "sent"
    ) -> str:
        """Record an alert trigger in alert_history."""
        entry_id = f"ah_{uuid.uuid4().hex[:12]}"
        now_expr = "NOW()" if self._is_pg else "datetime('now')"
        self._execute(
            f"INSERT INTO alert_history (id, rule_id, event_id, triggered_at, channel, status) "
            f"VALUES (?, ?, ?, {now_expr}, ?, ?)",
            (entry_id, rule_id, event_id, channel, status),
        )
        self.commit()
        return entry_id

    def get_recent_alert_count(self, rule_id: str, seconds: int = 60) -> int:
        """Count recent alert triggers for cooldown check."""
        if self._is_pg:
            cur = self._execute(
                "SELECT COUNT(*) FROM alert_history "
                "WHERE rule_id = ? AND triggered_at > NOW() - interval '1 second' * ?",
                (rule_id, seconds),
            )
        else:
            cur = self._execute(
                "SELECT COUNT(*) FROM alert_history "
                "WHERE rule_id = ? AND triggered_at > datetime('now', ?)",
                (rule_id, f"-{seconds} seconds"),
            )
        row = cur.fetchone()
        self._finish_read(cur)
        return row[0] if row else 0
