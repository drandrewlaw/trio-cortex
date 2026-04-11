from __future__ import annotations

import json

from cortex.db.base import TrioDBBase, logger


class StateMixin(TrioDBBase):
    # ── Pipeline State (persistent key-value per camera) ──

    def save_state(self, camera_id: str, key: str, value: float | str):
        """Save a pipeline state value (familiarity, thresholds, etc.)."""
        now_expr = "NOW()" if self._is_pg else "datetime('now')"
        try:
            fval = float(value)
            if self._is_pg:
                cur = self._get_conn().cursor()
                cur.execute(
                    f"INSERT INTO cortex.pipeline_state (camera_id, key, value_float, value_text, updated_at) VALUES (%s, %s, %s, NULL, {now_expr}) "
                    f"ON CONFLICT (camera_id, key) DO UPDATE SET value_float = EXCLUDED.value_float, value_text = NULL, updated_at = {now_expr}",
                    (camera_id, key, fval),
                )
            else:
                self._get_conn().execute(
                    f"INSERT OR REPLACE INTO {self._tbl('pipeline_state')} (camera_id, key, value_float, updated_at) VALUES (?,?,?,{now_expr})",
                    (camera_id, key, fval),
                )
        except (TypeError, ValueError):
            if self._is_pg:
                cur = self._get_conn().cursor()
                cur.execute(
                    f"INSERT INTO cortex.pipeline_state (camera_id, key, value_float, value_text, updated_at) VALUES (%s, %s, NULL, %s, {now_expr}) "
                    f"ON CONFLICT (camera_id, key) DO UPDATE SET value_float = NULL, value_text = EXCLUDED.value_text, updated_at = {now_expr}",
                    (camera_id, key, str(value)),
                )
            else:
                self._get_conn().execute(
                    f"INSERT OR REPLACE INTO {self._tbl('pipeline_state')} (camera_id, key, value_text, updated_at) VALUES (?,?,?,{now_expr})",
                    (camera_id, key, str(value)),
                )
        self.commit()

    def load_state(self, camera_id: str, key: str, default=None):
        """Load a pipeline state value. Always returns float for numeric values."""
        try:
            cur = self._execute(
                f"SELECT value_float, value_text FROM {self._tbl('pipeline_state')} WHERE camera_id=? AND key=?",
                (camera_id, key),
            )
            row = self._fetchone(cur)
            if row:
                if row[0] is not None:
                    return float(row[0])
                if row[1] is not None:
                    try:
                        return float(row[1])
                    except (TypeError, ValueError):
                        return row[1]
        except Exception as e:
            logger.warning("load_state error (%s/%s): %s", camera_id, key, e)
        return default

    # ── External Context ──

    def save_context(
        self, camera_id: str, timestamp: str, context_type: str, data: dict
    ):
        """Store external context (weather, etc.)."""
        cols = ["camera_id", "timestamp", "context_type", "data_json"]
        vals = (camera_id, timestamp, context_type, json.dumps(data))
        self._upsert(
            "external_context",
            cols,
            vals,
            conflict_cols=["camera_id", "timestamp", "context_type"],
        )
        self.commit()
