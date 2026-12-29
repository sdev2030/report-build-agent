"""SQLite persistence for finished reports.

`ReportStore` is the single persistence API used by the pipeline
(`nodes.persist_report_node`) and the FastAPI server (`app.py`).

Contract
--------
- ``save_report(record: dict) -> int``     insert a report, return its row id
- ``list_reports(limit, offset) -> list``  lightweight rows (no md/html body),
                                            newest first
- ``get_report(report_id) -> dict | None`` full row, JSON columns parsed
- ``delete_report(report_id) -> bool``     True if a row was deleted
- ``close()`` / context manager

Concurrency
-----------
SQLite in WAL mode tolerates concurrent readers/writers across connections
(the API server keeps one open; each pipeline run opens its own). A single
connection is guarded by a ``threading.Lock`` — sqlite3 connection objects
are not safe for concurrent use even with ``check_same_thread=False``.

Initialization (journal-mode switch + schema DDL) is additionally serialized
per database path across the whole process via :data:`_INIT_LOCKS`.
Racing those statements from many fresh connections on a brand-new DB file
causes a lock-inversion storm (SHARED vs RESERVED) that deadlocks until the
busy timeout fires — observed as intermittent ``database is locked``.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

# Kept in sync with schema.sql at the project root (applied idempotently).
_FALLBACK_SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    topic           TEXT    NOT NULL,
    title           TEXT    NOT NULL,
    filename_md     TEXT    NOT NULL DEFAULT '',
    filename_html   TEXT    NOT NULL DEFAULT '',
    md_path         TEXT    NOT NULL DEFAULT '',
    html_path       TEXT    NOT NULL DEFAULT '',
    markdown        TEXT    NOT NULL DEFAULT '',
    html            TEXT    NOT NULL DEFAULT '',
    outline         TEXT    NOT NULL DEFAULT '{}',
    sections        TEXT    NOT NULL DEFAULT '[]',
    sources         TEXT    NOT NULL DEFAULT '[]',
    errors          TEXT    NOT NULL DEFAULT '[]',
    section_count   INTEGER NOT NULL DEFAULT 0,
    source_count    INTEGER NOT NULL DEFAULT 0,
    word_count      INTEGER NOT NULL DEFAULT 0,
    token_usage     TEXT    NOT NULL DEFAULT '{}',
    claim_audit     TEXT    NOT NULL DEFAULT '{}',
    report_evaluation TEXT  NOT NULL DEFAULT '{}',
    revision_rounds INTEGER NOT NULL DEFAULT 0,
    retrieval_trace TEXT    NOT NULL DEFAULT '{}',
    settings_snapshot TEXT  NOT NULL DEFAULT '{}',
    review_metadata TEXT    NOT NULL DEFAULT '{}',
    model           TEXT    NOT NULL DEFAULT '',
    status          TEXT    NOT NULL DEFAULT 'completed',
    created_at      TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reports_created_at ON reports (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_reports_topic ON reports (topic);
"""

_SUMMARY_COLUMNS = (
    "id",
    "topic",
    "title",
    "filename_md",
    "filename_html",
    "md_path",
    "html_path",
    "section_count",
    "source_count",
    "word_count",
    "token_usage",
    "model",
    "revision_rounds",
    "status",
    "created_at",
)

_JSON_COLUMNS = (
    "outline",
    "sections",
    "sources",
    "errors",
    "token_usage",
    "claim_audit",
    "report_evaluation",
    "retrieval_trace",
    "settings_snapshot",
    "review_metadata",
)
_JSON_DEFAULTS = {
    "outline": {},
    "sections": [],
    "sources": [],
    "errors": [],
    "token_usage": {},
    "claim_audit": {},
    "report_evaluation": {},
    "retrieval_trace": {},
    "settings_snapshot": {},
    "review_metadata": {},
}

# Columns added after the initial schema; applied idempotently on open so
# existing databases migrate without data loss.
_MIGRATION_COLUMNS = {
    "token_usage": "TEXT NOT NULL DEFAULT '{}'",
    "claim_audit": "TEXT NOT NULL DEFAULT '{}'",
    "report_evaluation": "TEXT NOT NULL DEFAULT '{}'",
    "revision_rounds": "INTEGER NOT NULL DEFAULT 0",
    "retrieval_trace": "TEXT NOT NULL DEFAULT '{}'",
    "settings_snapshot": "TEXT NOT NULL DEFAULT '{}'",
    "review_metadata": "TEXT NOT NULL DEFAULT '{}'",
    "model": "TEXT NOT NULL DEFAULT ''",
}

# Per-path lock serializing the initialization phase (journal-mode switch +
# schema DDL) so many fresh connections can't deadlock on a new DB file.
_INIT_LOCKS: dict[str, threading.Lock] = {}
_INIT_LOCKS_GUARD = threading.Lock()


def _init_lock(db_path: str) -> threading.Lock:
    """Return the process-wide initialization lock for this database path."""
    with _INIT_LOCKS_GUARD:
        lock = _INIT_LOCKS.get(db_path)
        if lock is None:
            lock = threading.Lock()
            _INIT_LOCKS[db_path] = lock
        return lock


def _load_schema() -> str:
    """Prefer schema.sql at the project root; fall back to the embedded copy."""
    schema_path = Path(__file__).resolve().parent.parent / "schema.sql"
    try:
        return schema_path.read_text(encoding="utf-8")
    except OSError:
        return _FALLBACK_SCHEMA


def _json_text(value: Any) -> str:
    if value is None:
        return "[]"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _parse_json(text: str, default: Any) -> Any:
    if not text:
        return default
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return default



class ReportStore:
    """Thin, thread-safe wrapper over the ``reports`` SQLite table."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        path = Path(self.db_path)
        if path.parent and str(path.parent) not in ("", "."):
            path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with _init_lock(self.db_path):
            # `timeout=30.0` applies the busy timeout from the very first
            # statement (the journal-mode switch below), and the path-keyed
            # lock keeps the init phase off the lock-inversion storm.
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout = 30000")
            self._conn.executescript(_load_schema())
            self._conn.commit()
            # Lightweight migrations for DBs created before newer columns existed.
            for column, ddl in _MIGRATION_COLUMNS.items():
                try:
                    self._conn.execute(
                        f"ALTER TABLE reports ADD COLUMN {column} {ddl}"
                    )
                    self._conn.commit()
                except sqlite3.OperationalError:
                    pass  # column already exists

    # -- writes -------------------------------------------------------------

    def save_report(self, record: dict) -> int:
        """Insert a report; return the new row id."""
        cols = {
            "topic": str(record.get("topic") or ""),
            "title": str(record.get("title") or ""),
            "filename_md": str(record.get("filename_md") or ""),
            "filename_html": str(record.get("filename_html") or ""),
            "md_path": str(record.get("md_path") or ""),
            "html_path": str(record.get("html_path") or ""),
            "markdown": str(record.get("markdown") or ""),
            "html": str(record.get("html") or ""),
            "outline": _json_text(record.get("outline") or {}),
            "sections": _json_text(record.get("sections") or []),
            "sources": _json_text(record.get("sources") or []),
            "errors": _json_text(record.get("errors") or []),
            "section_count": int(record.get("section_count") or 0),
            "source_count": int(record.get("source_count") or 0),
            "word_count": int(record.get("word_count") or 0),
            "token_usage": _json_text(record.get("token_usage") or {}),
            "claim_audit": _json_text(record.get("claim_audit") or {}),
            "report_evaluation": _json_text(record.get("report_evaluation") or {}),
            "revision_rounds": int(record.get("revision_rounds") or 0),
            "retrieval_trace": _json_text(record.get("retrieval_trace") or {}),
            "settings_snapshot": _json_text(record.get("settings_snapshot") or {}),
            "review_metadata": _json_text(record.get("review_metadata") or {}),
            "model": str(record.get("model") or ""),
            "status": str(record.get("status") or "completed"),
            "created_at": str(record.get("created_at") or ""),
        }
        keys = ", ".join(cols)
        marks = ", ".join(f":{k}" for k in cols)
        sql = f"INSERT INTO reports ({keys}) VALUES ({marks})"
        with self._lock:
            cur = self._conn.execute(sql, cols)
            self._conn.commit()
            return int(cur.lastrowid)

    def delete_report(self, report_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM reports WHERE id = ?", (int(report_id),)
            )
            self._conn.commit()
            return cur.rowcount > 0

    # -- reads --------------------------------------------------------------

    def list_reports(self, limit: int = 100, offset: int = 0) -> list[dict]:
        """Lightweight rows (no markdown/html body), newest first."""
        limit = max(1, int(limit))
        offset = max(0, int(offset))
        cols = ", ".join(_SUMMARY_COLUMNS)
        sql = f"SELECT {cols} FROM reports ORDER BY id DESC LIMIT ? OFFSET ?"
        with self._lock:
            rows = self._conn.execute(sql, (limit, offset)).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            item["token_usage"] = _parse_json(
                item.get("token_usage") or "{}", default={}
            )
            results.append(item)
        return results

    def get_report(self, report_id: int) -> dict | None:
        """Full row; ``None`` when the id does not exist."""
        sql = "SELECT * FROM reports WHERE id = ?"
        with self._lock:
            row = self._conn.execute(sql, (int(report_id),)).fetchone()
        if row is None:
            return None
        out = dict(row)
        for col in _JSON_COLUMNS:
            out[col] = _parse_json(
                out.get(col) or "", default=_JSON_DEFAULTS.get(col, [])
            )
        return out

    # -- lifecycle ----------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    def __enter__(self) -> "ReportStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
