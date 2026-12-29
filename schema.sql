-- schema.sql — Report Generation Agent persistence schema (SQLite).
--
-- Applied idempotently by `report_agent/persistence.py` (ReportStore) on every
-- open; safe to run manually: `sqlite3 reports.db < schema.sql`
--
-- Design notes:
-- * WAL journal mode is set by the application (PRAGMA journal_mode=WAL) so
--   the API server and the CLI can read/write concurrently.
-- * The heavy generated content (markdown/html) is stored in the database so
--   reports survive even if the files under reports/ are deleted or moved.
-- * outline/sections/sources/errors are stored as JSON text (canonical
--   ordering for sections is applied before insertion).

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

-- Most-recent-first browsing (library list view).
CREATE INDEX IF NOT EXISTS idx_reports_created_at ON reports (created_at DESC);
-- Topic lookups / dedupe.
CREATE INDEX IF NOT EXISTS idx_reports_topic ON reports (topic);
