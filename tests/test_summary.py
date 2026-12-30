"""Hermetic tests for structured summary digests, salient selection, and heading cleanup."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from langchain_core.messages import HumanMessage

from report_agent import nodes
from tests.helpers import settings_factory as _settings


class FakeResp:
    def __init__(self, content: str, usage: dict | None = None):
        self.content = content
        self.usage_metadata = usage or {}



def test_summary_digest_uses_structured_sections_and_objective_key_points():
    settings = _settings(
        summary_digest_char_budget=1200,
        summary_word_min=1,
        summary_word_max=3,
    )
    sections = [
        {
            "heading": "1. Alpha",
            "body": (
                "HEAD_ONE opens the section with background. "
                + "Filler sentence repeats generic detail. " * 30
                + "TAIL_ONE reports 2025 results with [S2]."
            ),
            "index": 0,
        },
        {
            "heading": "2. Beta",
            "body": (
                "HEAD_TWO opens the second section. "
                + "Filler sentence repeats generic detail. " * 30
                + "TAIL_TWO reports 2025 figures with [S3]."
            ),
            "index": 1,
        },
    ]
    outline = {
        "report_title": "Summary Report",
        "sections": [
            {
                "heading": "1. Alpha",
                "objective": "OBJ_MARKER",
                "key_points": ["KP_MARKER"],
            },
            {
                "heading": "2. Beta",
                "objective": "OBJ_TWO",
                "key_points": ["KP_TWO"],
            },
        ],
    }

    captured = []

    def fake_invoke(messages):
        captured.append(messages)
        return FakeResp(
            "EXECUTIVE SUMMARY",
            {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )

    fake_llm = MagicMock()
    fake_llm.invoke.side_effect = fake_invoke

    with patch("report_agent.summary_review.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.synthesize_summary_node(
            {"topic": "T", "outline": outline, "sections": sections}, settings
        )

    prompt = next(m.content for m in captured[0] if isinstance(m, HumanMessage))
    assert "OBJ_MARKER" in prompt and "KP_MARKER" in prompt
    assert "OBJ_TWO" in prompt and "KP_TWO" in prompt
    assert "HEAD_ONE" in prompt and "TAIL_ONE" in prompt
    assert "HEAD_TWO" in prompt and "TAIL_TWO" in prompt
    assert "middle omitted" not in prompt
    assert out["summary"] == "EXECUTIVE SUMMARY"
    assert out["usage"]["total_tokens"] == 15


def test_summary_digest_includes_full_sections_when_budget_allows():
    sections = [
        {"heading": "1. Alpha", "body": "Alpha full body sentence with 2025 data.", "index": 0},
        {"heading": "2. Beta", "body": "Beta full body sentence with [S1] citation.", "index": 1},
    ]
    digest = nodes._build_summary_digest(sections, {"sections": []}, budget=5000)
    assert "Alpha full body sentence with 2025 data." in digest
    assert "Beta full body sentence with [S1] citation." in digest
    assert "middle omitted" not in digest


def test_summary_digest_preserves_all_sections_under_tight_budget():
    sections = [
        {
            "heading": f"S{i}: Topic{i}",
            "body": f"Concrete claim {i} with 2025 data [S{i}].",
            "index": i - 1,
        }
        for i in range(1, 11)
    ]
    digest = nodes._build_summary_digest(sections, {"sections": []}, budget=400)
    assert len(digest) <= 400
    assert all(f"S{i}:" in digest for i in range(1, 11))


def test_select_salient_sentences_keeps_cited_and_numeric_middle_claims():
    body = (
        "Opening generic sentence about the topic. "
        "Another plain filler sentence repeats itself. "
        "The middle claim reports 100 qubits in 2025 [S4] and changes the outlook. "
        "Final generic sentence repeats itself again."
    )
    selected = nodes._select_salient_sentences(
        body, "Quantum processors qubits outlook", max_chars=160
    )
    assert "middle claim reports 100 qubits in 2025 [S4]" in selected
    assert len(selected) <= 160


def test_summary_retry_fixes_word_budget_and_grounding_issues():
    settings = _settings()
    sections = [
        {
            "heading": "1. Quantum processors",
            "body": "Quantum processors reached 100 qubits in 2025 [S1].",
            "index": 0,
        }
    ]
    sources = [
        {
            "id": 1,
            "title": "Quantum source",
            "url": "https://example.com/q",
            "snippet": "",
            "read_state": "retrieved",
            "evidence": "Quantum processors reached 100 qubits in 2025.",
        }
    ]
    valid_summary = " ".join(
        ["Quantum processors reached 100 qubits in 2025 [S1]."] * 25
    )
    fake_llm = MagicMock()
    fake_llm.invoke.side_effect = [
        FakeResp("Executive summary is short and uncited.", {"total_tokens": 10}),
        FakeResp(valid_summary, {"total_tokens": 20}),
    ]
    with patch("report_agent.summary_review.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.synthesize_summary_node(
            {
                "topic": "quantum",
                "outline": {"report_title": "Quantum Report"},
                "sections": sections,
                "sources": sources,
            },
            settings,
        )
    assert fake_llm.invoke.call_count == 2
    assert out["summary"] == valid_summary
    assert out["usage"]["total_tokens"] == 30
    assert any("summary validation flagged" in e for e in out["errors"])
    assert not any("summary retained validation issues" in e for e in out["errors"])


def test_summary_audit_includes_summary_claims_and_gates():
    settings = _settings()
    settings.evaluator_enabled = False
    sections = [
        {
            "heading": "1. Quantum processors",
            "body": "Quantum processors reached 100 qubits in 2025 [S1].",
            "index": 0,
        }
    ]
    sources = [
        {
            "id": 1,
            "title": "Quantum source",
            "url": "https://example.com/q",
            "snippet": "",
            "read_state": "retrieved",
            "evidence": "Quantum processors reached 100 qubits in 2025.",
        }
    ]
    summary = (
        "Quantum processors reached 100 qubits in 2025 [S1]. "
        "Uncited executive outlook prose about quantum momentum."
    )
    out = nodes.evaluate_report_node(
        {
            "topic": "quantum",
            "outline": {"report_title": "Quantum Report", "sections": []},
            "sections": sections,
            "summary": summary,
            "sources": sources,
        },
        settings,
    )
    audit = out["claim_audit"]
    assert audit["metrics"]["prose_sentences"] == 3
    headings = {claim["section"] for claim in audit["claims"]}
    assert "Executive Summary" in headings
    assert any(
        "Executive Summary" in issue and "uncited" in issue
        for issue in audit["issues"]
    )


def test_summary_fallback_uses_salient_structured_excerpt_without_marker():
    settings = _settings()
    sections = [
        {
            "heading": "1. A",
            "body": "START opening claim in the report. " + "Filler words repeat here. " * 60 + "END_MARKER reports 2025 results.",
            "index": 0,
        }
    ]
    fake_llm = MagicMock()
    fake_llm.invoke.side_effect = RuntimeError("down")
    with patch("report_agent.summary_review.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.synthesize_summary_node(
            {"topic": "T", "outline": {}, "sections": sections}, settings
        )
    assert "START opening claim in the report." in out["summary"]
    assert "END_MARKER reports 2025 results." in out["summary"]
    assert "middle omitted" not in out["summary"]
    assert any("deterministic structured excerpt" in e for e in out["errors"])


def test_summary_fallback_combines_salient_content_from_all_sections():
    sections = [
        {
            "heading": "1. Quantum",
            "body": (
                "Quantum processors reached 100 qubits in 2025 [S1]. "
                + "Generic filler detail repeated. " * 10
            ),
            "index": 0,
        },
        {
            "heading": "2. Battery",
            "body": (
                "Ceramic electrolytes improve battery safety [S2]. "
                + "Generic filler detail repeated. " * 10
            ),
            "index": 1,
        },
    ]
    out = nodes._deterministic_summary_fallback(
        sections, {"sections": []}, max_chars=900
    )
    assert "Quantum processors reached 100 qubits in 2025 [S1]." in out
    assert "Ceramic electrolytes improve battery safety [S2]." in out


def test_write_section_strips_duplicate_generated_heading_and_counts_usage():
    settings = _settings(critic_enabled=False)
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = FakeResp(
        "### 2. Topic Name\n\n" + " ".join(["word"] * 400),
        {"input_tokens": 10, "output_tokens": 100, "total_tokens": 110},
    )
    state = {
        "topic": "topic",
        "report_title": "Title",
        "idx": 1,
        "total": 3,
        "spec": {"heading": "2. Topic Name", "objective": "o", "key_points": ["p"]},
        "other_headings": ["1. Intro", "3. End"],
        "brief": "",
        "word_min": 350,
        "word_max": 600,
        "sources": [],
    }
    with patch("report_agent.retrieval_drafting.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.write_section_node(state, settings)

    body = out["sections"][0]["body"]
    assert not body.startswith("###")
    assert body.startswith("word")
    assert out["usage"]["total_tokens"] == 110
    assert out["errors"] == []
