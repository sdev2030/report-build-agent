"""Hermetic tests for run token-budget/deadline guards and fallbacks."""

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

from report_agent import nodes
from report_agent.config import Settings
from tests.helpers import settings_factory

SUPPORTED_SOURCES = [
    {
        "id": 1,
        "title": "Quantum source",
        "url": "https://example.com/q",
        "snippet": "",
        "read_state": "retrieved",
        "evidence": "Quantum processors reached 100 qubits in 2025.",
    }
]



def _settings(**overrides) -> Settings:
    return settings_factory(**{"evaluator_enabled": True, **overrides})


def _sections():
    return [
        {
            "heading": "1. Quantum processors",
            "body": "Quantum processors reached 100 qubits in 2025 [S1].",
            "index": 0,
        }
    ]


def test_summary_skips_llm_when_token_budget_exceeded():
    settings = _settings(run_token_budget=100)
    fake_llm = MagicMock()
    state = {
        "topic": "quantum",
        "outline": {"report_title": "Quantum Report", "sections": []},
        "sections": _sections(),
        "usage": {"prompt_tokens": 60, "completion_tokens": 40, "total_tokens": 100},
    }
    with patch("report_agent.summary_review.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.synthesize_summary_node(state, settings)
    fake_llm.invoke.assert_not_called()
    assert out["summary"].strip()
    assert out["usage"]["total_tokens"] == 0
    assert any("summary LLM skipped" in e and "budget" in e for e in out["errors"])


def test_summary_skips_llm_when_deadline_exceeded():
    settings = _settings(run_deadline_s=10)
    fake_llm = MagicMock()
    state = {
        "topic": "quantum",
        "outline": {"report_title": "Quantum Report", "sections": []},
        "sections": _sections(),
        "usage": {"total_tokens": 10},
        "run_started_at": time.time() - 100,
    }
    with patch("report_agent.summary_review.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.synthesize_summary_node(state, settings)
    fake_llm.invoke.assert_not_called()
    assert any("summary LLM skipped" in e and "deadline" in e for e in out["errors"])


def test_outline_falls_back_when_budget_exceeded():
    settings = _settings(run_token_budget=100)
    fake_llm = MagicMock()
    state = {
        "topic": "quantum processors",
        "research_brief": "brief",
        "usage": {"total_tokens": 150},
    }
    with patch("report_agent.research_outline.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.plan_outline_node(state, settings)
    fake_llm.invoke.assert_not_called()
    assert out["outline"]["sections"]
    assert any("outline LLM skipped" in e for e in out["errors"])
    assert out["usage"]["total_tokens"] == 0


def test_evaluator_skips_optional_llm_on_budget_exceeded():
    settings = _settings(run_token_budget=100, semantic_verification_enabled=True)
    fake_llm = MagicMock()
    state = {
        "topic": "quantum",
        "outline": {"report_title": "Quantum Report", "sections": []},
        "sections": _sections(),
        "summary": "summary",
        "sources": SUPPORTED_SOURCES,
        "usage": {"total_tokens": 100},
        "errors": [],
    }
    with patch("report_agent.evaluation_revision.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.evaluate_report_node(state, settings)
    fake_llm.invoke.assert_not_called()
    ev = out["report_evaluation"]
    assert ev["status"] == "fallback"
    assert ev["llm_score"] is None
    assert ev["score"] == ev["deterministic_score"]
    assert out["claim_audit"]["semantic_verification"]["status"] == "budget-skipped"
    assert any("run token budget exceeded" in e for e in out["errors"])


def test_revision_skips_llm_when_budget_exceeded():
    settings = _settings(run_token_budget=100)
    fake_llm = MagicMock()
    state = {
        "topic": "quantum",
        "outline": {
            "report_title": "Quantum Report",
            "sections": [
                {"heading": "1. Quantum processors", "objective": "o", "key_points": ["p"]}
            ],
        },
        "sections": _sections(),
        "sources": SUPPORTED_SOURCES,
        "section_packets": {"0": "PACKET ZERO"},
        "research_brief": "brief",
        "report_evaluation": {"revise_sections": [0], "suggestions": "fix"},
        "usage": {"total_tokens": 120},
        "revision_rounds": 0,
    }
    with patch("report_agent.evaluation_revision.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.revise_report_sections_node(state, settings)
    fake_llm.invoke.assert_not_called()
    assert out["revision_rounds"] == 1
    assert out["sections"][0]["body"] == _sections()[0]["body"]
    assert any("revision LLM skipped" in e and "budget" in e for e in out["errors"])


def test_write_section_skips_llm_when_payload_budget_exceeded():
    settings = _settings(run_token_budget=100)
    fake_llm = MagicMock()
    state = {
        "topic": "quantum",
        "report_title": "Quantum Report",
        "idx": 0,
        "total": 1,
        "spec": {"heading": "1. Quantum processors", "objective": "o", "key_points": ["p"]},
        "other_headings": [],
        "brief": "brief",
        "packet": "packet",
        "word_min": 300,
        "word_max": 500,
        "sources": SUPPORTED_SOURCES,
        "budget_reasons": ["run token budget exceeded (150 >= 100 tokens)"],
    }
    with patch("report_agent.retrieval_drafting.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.write_section_node(state, settings)
    fake_llm.invoke.assert_not_called()
    assert out["usage"]["total_tokens"] == 0
    assert any("LLM skipped" in e and "budget" in e for e in out["errors"])
    assert out["sections"][0]["heading"] == "1. Quantum processors"
