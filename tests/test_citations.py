"""Tests for report_agent.citations.validate_citations."""

from __future__ import annotations

from report_agent.citations import SourceRegistry, validate_citations


def _sources(*ids: int) -> list[dict]:
    return [{"id": i, "title": f"S{i}", "url": f"https://x{i}.com"} for i in ids]


def test_valid_citations_pass():
    sections = [{"heading": "S1", "body": "Text [S1] and [S2]."}]
    issues = validate_citations(sections, _sources(1, 2))
    assert issues == []


def test_orphan_citation_flagged():
    sections = [{"heading": "S1", "body": "Text [S1] and [S99]."}]
    issues = validate_citations(sections, _sources(1))
    assert len(issues) == 1
    assert "[S99]" in issues[0]
    assert "error" in issues[0]


def test_missing_citations_warning():
    sections = [{"heading": "S1", "body": "No citations at all."}]
    issues = validate_citations(sections, _sources(1, 2))
    assert len(issues) == 1
    assert "warning" in issues[0]
    assert "no [S#] citations" in issues[0]


def test_empty_body_no_warning():
    """An empty section body should not trigger a missing-citation warning."""
    sections = [{"heading": "S1", "body": ""}]
    issues = validate_citations(sections, _sources(1))
    assert issues == []


def test_empty_sources_all_orphans():
    sections = [{"heading": "S1", "body": "Text [S1]."}]
    issues = validate_citations(sections, [])
    assert len(issues) == 1
    assert "[S1]" in issues[0]
    assert "error" in issues[0]


def test_multiple_orphans_same_section():
    sections = [{"heading": "S1", "body": "[S10] [S20]"}]
    issues = validate_citations(sections, _sources(1))
    assert len(issues) == 1
    assert "[S10]" in issues[0]
    assert "[S20]" in issues[0]


def test_multiple_sections_independent():
    sections = [
        {"heading": "A", "body": "Text [S1]."},
        {"heading": "B", "body": "No citations here."},
    ]
    issues = validate_citations(sections, _sources(1))
    assert len(issues) == 1
    assert "B" in issues[0]


def test_source_registry_register_and_dedupe():
    reg = SourceRegistry()
    id1 = reg.register("Title A", "https://a.com", "snippet")
    id_dup = reg.register("Title A dup", "https://a.com", "other")
    id2 = reg.register("Title B", "https://b.com", "snippet2")
    assert id1 == 1
    assert id_dup == 1  # same URL, same id
    assert id2 == 2
    items = reg.items()
    assert len(items) == 2
    reg.clear()
    assert reg.items() == []
