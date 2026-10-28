from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

LOGGER = logging.getLogger(__name__)


class TraceStore:
    """SQLite-backed store for per-turn agent traces and their spans.

    All public write methods are exception-safe: a failure here must never
    break a user-facing turn, so every write is wrapped in try/except and
    only logged via LOGGER.warning.
    """

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        self._conn = sqlite3.connect(
            str(self._db_path),
            detect_types=sqlite3.PARSE_DECLTYPES,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._ensure_schema()

    def close(self) -> None:
        self._conn.close()

    def _ensure_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    chat_id INTEGER,
                    started_at REAL, ended_at REAL,
                    user_input TEXT, final_response TEXT,
                    model TEXT,
                    session_items_before INTEGER,
                    pruned INTEGER DEFAULT 0, prune_summary TEXT,
                    error TEXT,
                    flagged INTEGER DEFAULT 0,
                    exported INTEGER DEFAULT 0
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS spans (
                    span_id TEXT PRIMARY KEY,
                    trace_id TEXT, parent_id TEXT,
                    kind TEXT,
                    name TEXT,
                    started_at REAL, ended_at REAL,
                    input TEXT, output TEXT,
                    tokens_in INTEGER, tokens_out INTEGER,
                    error TEXT,
                    FOREIGN KEY (trace_id) REFERENCES traces(trace_id) ON DELETE CASCADE
                )
                """
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id)")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_traces_chat_time ON traces(chat_id, started_at)"
            )

    def upsert_trace(
        self,
        trace_id: str,
        *,
        chat_id: Optional[int] = None,
        started_at: Optional[float] = None,
        ended_at: Optional[float] = None,
        user_input: Optional[str] = None,
        final_response: Optional[str] = None,
        model: Optional[str] = None,
        session_items_before: Optional[int] = None,
        pruned: Optional[bool] = None,
        prune_summary: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        """Insert a trace row, or merge new non-null fields into an existing one.

        Called from multiple sites (the SDK processor's on_trace_start/on_trace_end,
        and the turn-level bookkeeping in AgentRuntime._run) that each know a
        different subset of fields, so unset (None) fields never clobber a value
        already recorded by another caller.
        """
        try:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO traces (
                        trace_id, chat_id, started_at, ended_at, user_input, final_response,
                        model, session_items_before, pruned, prune_summary, error, flagged, exported
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0)
                    ON CONFLICT(trace_id) DO UPDATE SET
                        chat_id = COALESCE(excluded.chat_id, traces.chat_id),
                        started_at = COALESCE(excluded.started_at, traces.started_at),
                        ended_at = COALESCE(excluded.ended_at, traces.ended_at),
                        user_input = COALESCE(excluded.user_input, traces.user_input),
                        final_response = COALESCE(excluded.final_response, traces.final_response),
                        model = COALESCE(excluded.model, traces.model),
                        session_items_before = COALESCE(excluded.session_items_before, traces.session_items_before),
                        pruned = COALESCE(excluded.pruned, traces.pruned),
                        prune_summary = COALESCE(excluded.prune_summary, traces.prune_summary),
                        error = COALESCE(excluded.error, traces.error)
                    """,
                    (
                        trace_id,
                        chat_id,
                        started_at,
                        ended_at,
                        user_input,
                        final_response,
                        model,
                        session_items_before,
                        None if pruned is None else int(pruned),
                        prune_summary,
                        error,
                    ),
                )
        except Exception:  # noqa: BLE001
            LOGGER.warning("Failed to upsert trace %s", trace_id, exc_info=True)

    def insert_span(
        self,
        *,
        span_id: str,
        trace_id: str,
        parent_id: Optional[str],
        kind: str,
        name: Optional[str],
        started_at: Optional[float],
        ended_at: Optional[float],
        input: Optional[str] = None,
        output: Optional[str] = None,
        tokens_in: Optional[int] = None,
        tokens_out: Optional[int] = None,
        error: Optional[str] = None,
    ) -> None:
        try:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO spans (
                        span_id, trace_id, parent_id, kind, name,
                        started_at, ended_at, input, output, tokens_in, tokens_out, error
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        span_id,
                        trace_id,
                        parent_id,
                        kind,
                        name,
                        started_at,
                        ended_at,
                        input,
                        output,
                        tokens_in,
                        tokens_out,
                        error,
                    ),
                )
        except Exception:  # noqa: BLE001
            LOGGER.warning("Failed to insert span %s (trace=%s)", span_id, trace_id, exc_info=True)

    def mark_flagged(self, chat_id: int) -> Optional[str]:
        """Flag the most recent trace for `chat_id` as bad. Returns its trace_id, or
        None if this chat has no recorded trace."""
        try:
            with self._conn:
                row = self._conn.execute(
                    "SELECT trace_id FROM traces WHERE chat_id = ? ORDER BY started_at DESC LIMIT 1",
                    (chat_id,),
                ).fetchone()
                if row is None:
                    return None
                trace_id = row["trace_id"]
                self._conn.execute(
                    "UPDATE traces SET flagged = 1 WHERE trace_id = ?", (trace_id,)
                )
                return trace_id
        except Exception:  # noqa: BLE001
            LOGGER.warning("Failed to mark latest trace flagged for chat_id=%s", chat_id, exc_info=True)
            return None

    def latest_trace(self, chat_id: int) -> Optional[Dict[str, Any]]:
        try:
            row = self._conn.execute(
                "SELECT * FROM traces WHERE chat_id = ? ORDER BY started_at DESC LIMIT 1",
                (chat_id,),
            ).fetchone()
            return dict(row) if row is not None else None
        except Exception:  # noqa: BLE001
            LOGGER.warning("Failed to fetch latest trace for chat_id=%s", chat_id, exc_info=True)
            return None

    def spans_for(self, trace_id: str) -> List[Dict[str, Any]]:
        try:
            rows = self._conn.execute(
                "SELECT * FROM spans WHERE trace_id = ? ORDER BY started_at ASC, span_id ASC",
                (trace_id,),
            ).fetchall()
            return [dict(row) for row in rows]
        except Exception:  # noqa: BLE001
            LOGGER.warning("Failed to fetch spans for trace_id=%s", trace_id, exc_info=True)
            return []

    def flagged_unexported(self) -> List[Dict[str, Any]]:
        try:
            rows = self._conn.execute(
                "SELECT * FROM traces WHERE flagged = 1 AND exported = 0 ORDER BY started_at ASC"
            ).fetchall()
            return [dict(row) for row in rows]
        except Exception:  # noqa: BLE001
            LOGGER.warning("Failed to fetch flagged/unexported traces", exc_info=True)
            return []

    def mark_exported(self, trace_id: str) -> None:
        try:
            with self._conn:
                self._conn.execute(
                    "UPDATE traces SET exported = 1 WHERE trace_id = ?", (trace_id,)
                )
        except Exception:  # noqa: BLE001
            LOGGER.warning("Failed to mark trace exported trace_id=%s", trace_id, exc_info=True)

    def purge_older_than(self, days: int) -> None:
        if days <= 0:
            return
        cutoff = time.time() - days * 86400
        try:
            with self._conn:
                self._conn.execute("DELETE FROM traces WHERE started_at IS NOT NULL AND started_at < ?", (cutoff,))
        except Exception:  # noqa: BLE001
            LOGGER.warning("Failed to purge traces older than %d days", days, exc_info=True)


__all__ = ["TraceStore"]
