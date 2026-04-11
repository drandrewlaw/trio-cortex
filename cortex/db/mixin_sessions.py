from __future__ import annotations

import json

from cortex.db.base import TrioDBBase


class SessionsMixin(TrioDBBase):
    # ── Stream session persistence ────────────────────────────────────────

    def _ensure_stream_sessions_table(self):
        """Ensure stream_sessions table exists. PG tables managed by yoyo-migrations."""
        if self._is_pg:
            return  # Managed by yoyo-migrations
        self._execute("""
            CREATE TABLE IF NOT EXISTS stream_sessions (
                session_id TEXT PRIMARY KEY,
                provider_type TEXT NOT NULL,
                source_url TEXT NOT NULL,
                state TEXT NOT NULL,
                created_at TEXT NOT NULL,
                activated_at TEXT,
                closed_at TEXT,
                metadata_json TEXT DEFAULT '{}',
                error TEXT,
                retry_count INTEGER DEFAULT 0
            )
        """)
        self.commit()

    async def save_stream_session(self, session) -> None:
        """Persist a StreamSession to the database."""
        self._ensure_stream_sessions_table()
        self._upsert(
            "stream_sessions",
            [
                "session_id",
                "provider_type",
                "source_url",
                "state",
                "created_at",
                "activated_at",
                "closed_at",
                "metadata_json",
                "error",
                "retry_count",
            ],
            (
                session.session_id,
                session.provider_type.value
                if hasattr(session.provider_type, "value")
                else str(session.provider_type),
                session.source_url,
                session.state.value
                if hasattr(session.state, "value")
                else str(session.state),
                self._ts(session.created_at),
                self._ts(session.activated_at) or None,
                self._ts(session.closed_at) or None,
                json.dumps(session.metadata) if session.metadata else "{}",
                session.error,
                session.retry_count,
            ),
            conflict_cols=["session_id"],
        )
        self.commit()

    def _save_stream_session_sync(self, session) -> None:
        """Synchronous save of a stream session to the database."""
        self._ensure_stream_sessions_table()
        self._upsert(
            "stream_sessions",
            [
                "session_id",
                "provider_type",
                "source_url",
                "state",
                "created_at",
                "activated_at",
                "closed_at",
                "metadata_json",
                "error",
                "retry_count",
            ],
            (
                session.session_id,
                session.provider_type.value
                if hasattr(session.provider_type, "value")
                else str(session.provider_type),
                session.source_url,
                session.state.value
                if hasattr(session.state, "value")
                else str(session.state),
                self._ts(session.created_at),
                self._ts(session.activated_at) or None,
                self._ts(session.closed_at) or None,
                json.dumps(session.metadata) if session.metadata else "{}",
                session.error,
                session.retry_count,
            ),
            conflict_cols=["session_id"],
        )
        self.commit()

    async def get_stream_session(self, session_id: str) -> dict | None:
        """Get a single stream session record."""
        self._ensure_stream_sessions_table()
        cur = self._execute(
            f"SELECT * FROM {self._tbl('stream_sessions')} WHERE session_id = ?",
            (session_id,),
        )
        rows = self._fetchall(cur)
        if not rows:
            return None
        return self._stream_session_row(rows[0])

    async def get_active_stream_sessions(self) -> list[dict]:
        """Get all non-closed/non-draining sessions."""
        self._ensure_stream_sessions_table()
        cur = self._execute(
            f"SELECT * FROM {self._tbl('stream_sessions')} WHERE state NOT IN (?, ?)",
            ("closed", "draining"),
        )
        rows = self._fetchall(cur)
        return [self._stream_session_row(r) for r in rows]

    async def update_stream_session_state(
        self,
        session_id: str,
        state: str,
        error: str | None = None,
        closed_at=None,
    ) -> None:
        """Update just the state of a session."""
        self._ensure_stream_sessions_table()
        if closed_at is not None:
            self._execute(
                f"UPDATE {self._tbl('stream_sessions')} SET state = ?, error = ?, closed_at = ? WHERE session_id = ?",
                (state, error, self._ts(closed_at), session_id),
            )
        else:
            self._execute(
                f"UPDATE {self._tbl('stream_sessions')} SET state = ?, error = ? WHERE session_id = ?",
                (state, error, session_id),
            )
        self.commit()

    def _update_stream_session_state_sync(
        self,
        session_id: str,
        state: str,
        error: str | None = None,
        closed_at=None,
    ) -> None:
        """Synchronous update of stream session state."""
        self._ensure_stream_sessions_table()
        if closed_at is not None:
            self._execute(
                f"UPDATE {self._tbl('stream_sessions')} SET state = ?, error = ?, closed_at = ? WHERE session_id = ?",
                (state, error, self._ts(closed_at), session_id),
            )
        else:
            self._execute(
                f"UPDATE {self._tbl('stream_sessions')} SET state = ?, error = ? WHERE session_id = ?",
                (state, error, session_id),
            )
        self.commit()

    async def delete_stream_session(self, session_id: str) -> None:
        """Hard delete a session record."""
        self._ensure_stream_sessions_table()
        self._execute(
            f"DELETE FROM {self._tbl('stream_sessions')} WHERE session_id = ?",
            (session_id,),
        )
        self.commit()

    def _stream_session_row(self, row) -> dict:
        """Convert a DB row to a dict."""
        if isinstance(row, dict):
            d = dict(row)
        else:
            d = {
                "session_id": row[0],
                "provider_type": row[1],
                "source_url": row[2],
                "state": row[3],
                "created_at": row[4],
                "activated_at": row[5],
                "closed_at": row[6],
                "metadata_json": row[7],
                "error": row[8],
                "retry_count": row[9],
            }
        d["metadata"] = self._json_load(d.get("metadata_json", "{}"), {})
        d["created_at"] = self._ts(d.get("created_at"))
        d["activated_at"] = self._ts(d.get("activated_at"))
        d["closed_at"] = self._ts(d.get("closed_at"))
        d["retry_count"] = d.get("retry_count") or 0
        return d
