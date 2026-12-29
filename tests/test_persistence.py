"""Tests for report_agent.persistence (ReportStore over SQLite)."""

from __future__ import annotations

from pathlib import Path

import pytest

from report_agent.persistence import ReportStore, _FALLBACK_SCHEMA, _json_text, _parse_json


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    return tmp_path / "reports.db"


def _record(**over):
    base = {
        "topic": "topic",
        "title": "Title",
        "markdown": "# md",
        "html": "<html></html>",
        "outline": {"report_title": "Title", "sections": []},
        "sections": [{"heading": "A", "body": "b", "index": 0}],
        "sources": [{"id": 1, "title": "S", "url": "https://x"}],
        "errors": ["e1"],
        "section_count": 1,
        "source_count": 1,
        "word_count": 2,
        "status": "completed",
        "md_path": "/tmp/a.md",
        "html_path": "/tmp/a.html",
        "filename_md": "a.md",
        "filename_html": "a.html",
        "created_at": "2026-01-01T00:00:00",
    }
    base.update(over)
    return base


def test_open_creates_schema_idempotent(db):
    store = ReportStore(db)
    store.close()
    store2 = ReportStore(db)  # second open on the same file must succeed
    assert store2.list_reports() == []
    store2.close()
    assert db.is_file()


def test_open_creates_parent_dir(tmp_path):
    deep = tmp_path / "a" / "b" / "r.db"
    with ReportStore(deep) as store:
        assert store.list_reports() == []
    assert deep.is_file()


def test_save_and_get_roundtrip(db):
    store = ReportStore(db)
    rid = store.save_report(_record())
    row = store.get_report(rid)
    assert row is not None
    assert row["id"] == rid
    assert row["topic"] == "topic"
    assert row["title"] == "Title"
    assert row["markdown"] == "# md"
    assert row["html"] == "<html></html>"
    assert row["md_path"] == "/tmp/a.md"
    assert row["section_count"] == 1
    assert row["word_count"] == 2
    assert row["status"] == "completed"
    # JSON columns come back parsed
    assert isinstance(row["sections"], list)
    assert row["sections"][0]["heading"] == "A"
    assert isinstance(row["sources"], list)
    assert row["sources"][0]["id"] == 1
    assert isinstance(row["errors"], list)
    assert row["errors"] == ["e1"]
    assert row["outline"]["report_title"] == "Title"
    store.close()


def test_save_defaults_for_missing_fields(db):
    store = ReportStore(db)
    rid = store.save_report({"topic": "t", "title": "T", "created_at": "x"})
    row = store.get_report(rid)
    assert row["markdown"] == ""
    assert row["outline"] == {}
    assert row["sections"] == []
    assert row["errors"] == []
    assert row["section_count"] == 0
    assert row["status"] == "completed"
    store.close()


def test_list_reports_newest_first_and_paging(db):
    store = ReportStore(db)
    for i in range(5):
        store.save_report(_record(topic=f"t{i}", title=f"T{i}"))
    rows = store.list_reports(limit=3, offset=0)
    assert [r["topic"] for r in rows] == ["t4", "t3", "t2"]
    rows2 = store.list_reports(limit=3, offset=3)
    assert [r["topic"] for r in rows2] == ["t1", "t0"]
    # summary rows never carry the heavy body columns
    for r in rows:
        assert "markdown" not in r
        assert "html" not in r
    store.close()


def test_get_missing_returns_none(db):
    store = ReportStore(db)
    assert store.get_report(999) is None
    store.close()


def test_delete(db):
    store = ReportStore(db)
    rid = store.save_report(_record())
    assert store.delete_report(rid) is True
    assert store.get_report(rid) is None
    assert store.delete_report(rid) is False  # second delete: no row
    store.close()


def test_unicode_roundtrip(db):
    store = ReportStore(db)
    rid = store.save_report(
        _record(topic="量子计算 现状", sections=[{"heading": "简介", "body": "…", "index": 0}])
    )
    row = store.get_report(rid)
    assert row["topic"] == "量子计算 现状"
    assert row["sections"][0]["heading"] == "简介"
    store.close()


def test_concurrent_saves_no_lost_rows(db):
    """Many threads saving concurrently must not lose rows (WAL + lock)."""
    import threading

    n = 20
    errors: list = []

    def worker(i: int):
        try:
            store = ReportStore(db)
            store.save_report(_record(topic=f"t{i}", title=f"T{i}"))
            store.close()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    store = ReportStore(db)
    assert len(store.list_reports(limit=n)) == n
    store.close()


def test_token_usage_json_roundtrip_and_list_parses(db):
    store = ReportStore(db)
    rid = store.save_report(
        _record(token_usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
    )
    row = store.get_report(rid)
    assert row["token_usage"] == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    rows = store.list_reports()
    assert rows[0]["token_usage"] == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    store.close()


def test_json_text_and_parse_helpers():
    assert _json_text(None) == "[]"
    assert _json_text(["a"]) == '["a"]'
    assert _json_text('{"x": 1}') == '{"x": 1}'  # pre-serialized strings pass through
    assert _parse_json("", []) == []
    assert _parse_json('{"a": 1}', default=[]) == {"a": 1}
    assert _parse_json("not json", default=[]) == []


def test_schema_file_matches_fallback(db):
    """schema.sql (if present at the project root) must create the same table
    shape as the embedded fallback — verify via PRAGMA table_info."""
    import re
    import sqlite3

    root = Path(__file__).resolve().parent.parent
    schema_file = root / "schema.sql"
    if schema_file.is_file():
        schema_text = schema_file.read_text(encoding="utf-8")

        def normalized_ddl(text: str) -> list[str]:
            return [
                re.sub(r"\s+", " ", line.strip())
                for line in text.splitlines()
                if line.strip() and not line.strip().startswith("--")
            ]

        assert normalized_ddl(schema_text) == normalized_ddl(_FALLBACK_SCHEMA)

        conn = sqlite3.connect(str(db))
        conn.executescript(schema_text)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(reports)")}
        conn.close()
        expected = {
            "id", "topic", "title", "filename_md", "filename_html", "md_path",
            "html_path", "markdown", "html", "outline", "sections", "sources",
            "errors", "section_count", "source_count", "word_count", "status",
            "created_at", "token_usage", "claim_audit", "report_evaluation",
            "revision_rounds", "retrieval_trace", "settings_snapshot",
            "review_metadata", "model",
        }
        assert cols == expected


def test_sota_metadata_roundtrip(db):
    store = ReportStore(db)
    rid = store.save_report(
        _record(
            claim_audit={"metrics": {"evidence_coverage": 0.8}, "issues": []},
            report_evaluation={"score": 8.75, "llm_score": 7.0, "rubric": {"score": 8.75}},
            revision_rounds=2,
            retrieval_trace={"fetch_count": 3, "sections": []},
            settings_snapshot={"model": "test-model", "retrieval": {"fetch_top": 3}},
            review_metadata={"action": "edit", "edited_indices": [1]},
            model="test-model",
        )
    )
    row = store.get_report(rid)
    assert row["claim_audit"]["metrics"]["evidence_coverage"] == 0.8
    assert row["report_evaluation"]["score"] == 8.75
    assert row["revision_rounds"] == 2
    assert row["retrieval_trace"]["fetch_count"] == 3
    assert row["settings_snapshot"]["model"] == "test-model"
    assert row["review_metadata"]["action"] == "edit"
    assert row["review_metadata"]["edited_indices"] == [1]
    assert row["model"] == "test-model"
    summary = store.list_reports()[0]
    assert summary["model"] == "test-model"
    assert summary["revision_rounds"] == 2
    store.close()


def test_open_migrates_legacy_database(db):
    import sqlite3

    conn = sqlite3.connect(str(db))
    conn.executescript(
        """
        CREATE TABLE reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT NOT NULL,
            title TEXT NOT NULL,
            filename_md TEXT NOT NULL DEFAULT '',
            filename_html TEXT NOT NULL DEFAULT '',
            md_path TEXT NOT NULL DEFAULT '',
            html_path TEXT NOT NULL DEFAULT '',
            markdown TEXT NOT NULL DEFAULT '',
            html TEXT NOT NULL DEFAULT '',
            outline TEXT NOT NULL DEFAULT '[]',
            sections TEXT NOT NULL DEFAULT '[]',
            sources TEXT NOT NULL DEFAULT '[]',
            errors TEXT NOT NULL DEFAULT '[]',
            section_count INTEGER NOT NULL DEFAULT 0,
            source_count INTEGER NOT NULL DEFAULT 0,
            word_count INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'completed',
            created_at TEXT NOT NULL
        );
        INSERT INTO reports (topic, title, created_at) VALUES ('legacy', 'Legacy', '2025-01-01');
        """
    )
    conn.commit()
    conn.close()
    store = ReportStore(db)
    row = store.get_report(1)
    assert row["topic"] == "legacy"
    assert row["token_usage"] == {}
    assert row["claim_audit"] == {}
    assert row["report_evaluation"] == {}
    assert row["revision_rounds"] == 0
    assert row["retrieval_trace"] == {}
    assert row["settings_snapshot"] == {}
    assert row["review_metadata"] == {}
    assert row["model"] == ""
    store.close()
