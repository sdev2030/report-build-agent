"""Hermetic tests for HTML rendering/sanitization in report_agent.report."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from typing import cast
from unittest.mock import patch

from report_agent.compile_persist import compile_report_node, persist_report_node
from report_agent.config import Settings
from report_agent.persistence import ReportStore
from report_agent.state import ReportState
from report_agent.writing_helpers import (
    _clean_section_body,
    _strip_leading_section_heading,
)
from report_agent.report import (
    REPORT_HTML_CSP,
    _sanitize_html_fragment,
    markdown_to_html,
    render_markdown,
    write_report_files,
)
import report_agent.report as report_module


def test_sanitizer_strips_scripts_and_dangerous_tags():
    html = _sanitize_html_fragment(
        "<h1>Title</h1><script>alert('xss')</script><iframe src='evil'></iframe>"
        "<img src='x' onerror='alert(2)'><form action='x'><input name='q'></form>"
    )
    assert "<script" not in html and "alert('xss')" not in html
    assert "<iframe" not in html and "evil" not in html
    assert "<img" not in html and "onerror" not in html
    assert "<form" not in html and "<input" not in html


def test_sanitizer_strips_event_attrs_and_unsafe_hrefs():
    html = _sanitize_html_fragment(
        '<div onclick="bad()">text</div>'
        '<a href="javascript:alert(1)">bad link</a>'
        '<a href="https://example.com" title="ok">good link</a>'
    )
    assert "onclick" not in html
    assert "javascript:" not in html
    assert "bad link" in html
    assert 'href="https://example.com"' in html
    assert 'title="ok"' in html


def test_markdown_to_html_preserves_safe_report_markup():
    md = (
        "# Report Title\n\n"
        "## Executive Summary\n\n"
        "**bold** text with [source link](https://example.com/source).\n\n"
        "```python\nprint('safe')\n```\n"
    )
    html = markdown_to_html(md, title="Report Title")
    assert "<title>Report Title</title>" in html
    assert "<h1" in html and "<h2" in html
    assert "<strong>bold</strong>" in html
    assert 'href="https://example.com/source"' in html
    assert "<pre>" in html and "<code" in html
    assert "id=" in html


def test_markdown_to_html_title_is_escaped():
    html = markdown_to_html("# Body", title="<script>Report & Co</script>")
    assert "<title>&lt;script&gt;Report &amp; Co&lt;/script&gt;</title>" in html


def test_markdown_to_html_includes_content_security_policy_meta():
    html = markdown_to_html("# Report")
    meta = f'<meta http-equiv="Content-Security-Policy" content="{REPORT_HTML_CSP}">'
    assert meta in html
    assert html.index(meta) < html.index("<style>")
    assert "default-src 'none'" in REPORT_HTML_CSP
    assert "style-src 'unsafe-inline'" in REPORT_HTML_CSP


def test_strip_leading_section_heading():
    heading = "2. Key Milestones and Corporate Roadmaps"
    body = f"### {heading}\n\nBody text."
    assert _strip_leading_section_heading(body, heading) == "Body text."
    assert _strip_leading_section_heading("### Subheading\n\nBody.", heading) == "### Subheading\n\nBody."
    fenced = f"```markdown\n### {heading}\n\nBody text.\n```"
    assert _clean_section_body(fenced, heading) == "Body text."


def test_duplicate_section_headings_get_unique_resolvable_toc_anchors():
    state = {
        "topic": "T",
        "outline": {"report_title": "Report", "sections": []},
        "sections": [
            {"heading": "1. Same", "body": "A", "index": 0},
            {"heading": "1. Same", "body": "B", "index": 1},
        ],
        "summary": "S",
        "sources": [],
        "errors": [],
        "usage": {},
    }
    md = render_markdown(state, Settings())
    anchors = re.findall(r"\]\(#([^)]+)\)", md)
    assert anchors == ["1-same", "1-same-1"]
    html = markdown_to_html(md, title="Report")
    ids = set(re.findall(r'<h[1-3] id="([^"]+)"', html))
    assert all(anchor in ids for anchor in anchors)


def test_write_report_files_avoids_same_second_collisions(tmp_path, monkeypatch):
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 1, 12, 0, 0)

    monkeypatch.setattr(report_module, "datetime", FixedDateTime)
    settings = Settings(db_path="", out_dir=str(tmp_path), also_html=True)
    state = {
        "topic": "Same Topic",
        "outline": {"report_title": "Same Report", "sections": []},
        "sections": [],
        "summary": "",
        "sources": [],
        "errors": [],
    }
    p1 = write_report_files("md-one", state, settings)
    p2 = write_report_files("md-two", state, settings)
    assert p1 != p2
    assert len(p1) == 2 and len(p2) == 2
    assert Path(p1[0]).read_text(encoding="utf-8") == "md-one"
    assert Path(p2[0]).read_text(encoding="utf-8") == "md-two"
    assert Path(p1[1]).is_file() and Path(p2[1]).is_file()
    assert p1[1] != p2[1]


def test_write_report_files_reports_html_failure_without_mutating_state(tmp_path):
    settings = Settings(db_path="", out_dir=str(tmp_path), also_html=True)
    state = cast(
        ReportState,
        {
            "topic": "probe",
            "outline": {"report_title": "Probe"},
            "sections": [
                {
                    "heading": "1. A",
                    "body": "Body text with enough words to render.",
                    "index": 0,
                }
            ],
            "summary": "Summary text.",
            "sources": [],
            "errors": ["prior"],
            "usage": {},
        },
    )
    diagnostics: list[str] = []
    with patch.object(
        report_module, "markdown_to_html", side_effect=RuntimeError("html boom")
    ):
        paths = write_report_files("# md", state, settings, diagnostics=diagnostics)
    assert len(paths) == 1
    assert diagnostics == ["html rendering skipped: html boom"]
    assert state.get("errors") == ["prior"]


def test_compile_report_node_preserves_html_failure_diagnostic(tmp_path):
    settings = Settings(
        db_path="",
        out_dir=str(tmp_path),
        claim_audit_enabled=False,
        semantic_verification_enabled=False,
        also_html=True,
    )
    state = cast(
        ReportState,
        {
            "topic": "probe",
            "outline": {"report_title": "Probe"},
            "sections": [
                {
                    "heading": "1. A",
                    "body": "Body text with enough words to render.",
                    "index": 0,
                }
            ],
            "summary": "Summary text.",
            "sources": [],
            "errors": ["prior"],
            "usage": {},
        },
    )
    with patch.object(
        report_module, "markdown_to_html", side_effect=RuntimeError("html boom")
    ):
        out = compile_report_node(state, settings)
    assert out["errors"] == ["html rendering skipped: html boom"]
    assert state.get("errors") == ["prior"]
    assert "html rendering skipped: html boom" in out["report_markdown"]
    assert len(out["output_paths"]) == 1


def test_persist_report_status_reflects_degraded_signals(tmp_path):
    settings = Settings(
        db_path=str(tmp_path / "status.db"),
        out_dir=str(tmp_path / "status-out"),
        claim_audit_enabled=False,
        semantic_verification_enabled=False,
        also_html=False,
    )
    base = cast(
        ReportState,
        {
            "topic": "probe",
            "outline": {"report_title": "Probe"},
            "sections": [
                {
                    "heading": "1. A",
                    "body": "Body text with enough words to render.",
                    "index": 0,
                }
            ],
            "summary": "Summary text.",
            "sources": [],
            "errors": [],
            "usage": {},
            "report_markdown": "# Probe",
            "output_paths": [str(tmp_path / "status-out" / "probe.md")],
            "claim_audit": {},
            "report_evaluation": {"status": "llm", "score": 8.0},
            "retrieval_trace": {},
            "review_metadata": {},
            "revision_rounds": 0,
        },
    )

    def persist(state: ReportState) -> dict:
        store = ReportStore(settings.db_path)
        try:
            rid = persist_report_node(state, settings)["report_id"]
            row = store.get_report(rid)
            assert row is not None
            return row
        finally:
            store.close()

    clean = persist(base)
    assert clean["status"] == "completed"

    degraded_errors = cast(
        ReportState, {**base, "errors": ["research brief missing"]}
    )
    assert persist(degraded_errors)["status"] == "degraded"

    degraded_fallback = cast(
        ReportState,
        {**base, "report_evaluation": {"status": "fallback", "score": 7.0}},
    )
    assert persist(degraded_fallback)["status"] == "degraded"

    degraded_skipped_revision = cast(
        ReportState,
        {
            **base,
            "report_evaluation": {
                "status": "llm",
                "score": 8.0,
                "post_review_revision_skipped": True,
            },
        },
    )
    assert persist(degraded_skipped_revision)["status"] == "degraded"
