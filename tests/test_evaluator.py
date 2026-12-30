"""Hermetic tests for report-level evaluator and bounded revision loop."""

from __future__ import annotations

from typing import cast
from unittest.mock import MagicMock, patch

from langchain_core.messages import HumanMessage

from report_agent import compile_persist, nodes
from report_agent.config import Settings
from report_agent.evaluation_revision import _parse_evaluator_response
from tests.helpers import settings_factory
from report_agent.graph import build_report_graph, route_after_evaluation
from report_agent.report import render_markdown
from report_agent.state import ReportState


class FakeResp:
    def __init__(self, content: str, usage: dict | None = None):
        self.content = content
        self.usage_metadata = usage or {}



def _settings(**overrides) -> Settings:
    return settings_factory(**{"evaluator_enabled": True, **overrides})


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


def _supported_sections():
    return [
        {
            "heading": "1. Quantum processors",
            "body": "Quantum processors reached 100 qubits in 2025 [S1].",
            "index": 0,
        }
    ]


def _uncited_sections():
    return [
        {
            "heading": "1. Quantum processors",
            "body": "This paragraph contains uncited prose about quantum processors without citations.",
            "index": 0,
        },
        {
            "heading": "2. Outlook",
            "body": "This paragraph contains uncited outlook prose without citations.",
            "index": 1,
        },
    ]


def test_evaluator_settings_clamped():
    s = Settings(
        evaluator_min_score=99,
        evaluator_max_tokens=0,
        evaluator_max_revision_rounds=-2,
        evaluator_max_sections_to_revise=0,
    )
    assert s.evaluator_min_score == 10.0
    assert s.evaluator_max_tokens == 1
    assert s.evaluator_max_revision_rounds == 0
    assert s.evaluator_max_sections_to_revise == 1


def test_evaluator_llm_high_score_clean_report():
    settings = _settings()
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = FakeResp(
        '{"score": 9.0, "issues": [], "revise_sections": [], "suggestions": ""}',
        {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
    )
    state = {
        "topic": "quantum",
        "outline": {"report_title": "Quantum Report", "sections": []},
        "sections": _supported_sections(),
        "summary": "summary",
        "sources": SUPPORTED_SOURCES,
    }
    with patch("report_agent.evaluation_revision.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.evaluate_report_node(state, settings)
    ev = out["report_evaluation"]
    assert ev["enabled"] is True
    assert ev["status"] == "llm"
    assert ev["llm_score"] == 9.0
    assert ev["deterministic_score"] == 7.7
    assert ev["score"] == 7.7
    assert ev["llm_advisory_score"] == 9.0
    assert ev["rubric"]["score"] == 7.7
    assert ev["revise_sections"] == []
    assert out["usage"]["total_tokens"] == 30
    assert out["claim_audit"]["issues"] == []


def test_evaluator_deterministic_caps_high_llm_score():
    settings = _settings()
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = FakeResp(
        '{"score": 9.0, "issues": ["weak"], "revise_sections": [0], "suggestions": "fix"}'
    )
    state = {
        "topic": "quantum",
        "outline": {"report_title": "Quantum Report", "sections": []},
        "sections": _uncited_sections(),
        "summary": "",
        "sources": SUPPORTED_SOURCES,
    }
    with patch("report_agent.evaluation_revision.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.evaluate_report_node(state, settings)
    ev = out["report_evaluation"]
    assert ev["llm_score"] == 9.0
    assert ev["deterministic_score"] < settings.evaluator_min_score
    assert ev["score"] == ev["deterministic_score"]
    assert ev["score"] == min(ev["llm_score"], ev["deterministic_score"])
    assert ev["revise_sections"] == [0, 1]
    assert ev["status"] == "llm"


def test_evaluator_falls_back_on_llm_failure():
    settings = _settings()
    fake_llm = MagicMock()
    fake_llm.invoke.side_effect = RuntimeError("down")
    state = {
        "topic": "quantum",
        "outline": {"report_title": "Quantum Report", "sections": []},
        "sections": _uncited_sections(),
        "summary": "",
        "sources": SUPPORTED_SOURCES,
        "revision_rounds": 0,
    }
    with patch("report_agent.evaluation_revision.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.evaluate_report_node(state, settings)
    ev = out["report_evaluation"]
    assert ev["status"] == "fallback"
    assert ev["llm_score"] is None
    assert ev["score"] == ev["deterministic_score"]
    assert ev["revise_sections"] == [0, 1]
    assert any("report evaluator failed" in e for e in out["errors"])
    assert ev["revision_rounds"] == 0


def test_evaluator_falls_back_on_invalid_json():
    settings = _settings()
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = FakeResp("not valid json")
    state = {
        "topic": "quantum",
        "outline": {"report_title": "Quantum Report", "sections": []},
        "sections": _uncited_sections(),
        "sources": SUPPORTED_SOURCES,
    }
    with patch("report_agent.evaluation_revision.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.evaluate_report_node(state, settings)
    ev = out["report_evaluation"]
    assert ev["status"] == "fallback"
    assert ev["llm_score"] is None
    assert any("invalid JSON" in e for e in out["errors"])


def test_evaluator_filters_invalid_revision_indexes():
    settings = _settings()
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = FakeResp(
        '{"score": 4.0, "issues": ["bad"], "revise_sections": [0, 99, "bad", -1], "suggestions": "fix"}'
    )
    state = {
        "topic": "quantum",
        "outline": {"report_title": "Quantum Report", "sections": []},
        "sections": _supported_sections(),
        "sources": SUPPORTED_SOURCES,
    }
    with patch("report_agent.evaluation_revision.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.evaluate_report_node(state, settings)
    ev = out["report_evaluation"]
    assert ev["llm_score"] == 4.0
    assert ev["score"] == ev["deterministic_score"]
    assert ev["score"] == ev["rubric"]["score"]
    assert ev["revise_sections"] == [0]
    assert ev["needs_revision"] is True


def test_evaluator_disabled_skips_llm():
    settings = _settings(evaluator_enabled=False)
    fake_llm = MagicMock()
    state = {
        "topic": "quantum",
        "outline": {"report_title": "Quantum Report", "sections": []},
        "sections": _supported_sections(),
        "sources": SUPPORTED_SOURCES,
    }
    with patch("report_agent.evaluation_revision.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.evaluate_report_node(state, settings)
    ev = out["report_evaluation"]
    assert ev["enabled"] is False
    assert ev["status"] == "disabled"
    assert ev["revise_sections"] == []
    fake_llm.invoke.assert_not_called()


def test_revise_report_sections_replaces_body_and_accounts_usage():
    settings = _settings(evaluator_max_sections_to_revise=2)
    improved = " ".join(["grounded"] * 400) + " [S1]"
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = FakeResp(
        improved, {"input_tokens": 30, "output_tokens": 80, "total_tokens": 110}
    )
    state = {
        "topic": "quantum",
        "outline": {
            "report_title": "Quantum Report",
            "sections": [
                {"heading": "1. Quantum processors", "objective": "o", "key_points": ["p"]},
                {"heading": "2. Outlook", "objective": "o2", "key_points": ["p2"]},
            ],
        },
        "sections": _uncited_sections(),
        "sources": SUPPORTED_SOURCES,
        "section_packets": {"0": "PACKET ZERO", "1": "PACKET ONE"},
        "research_brief": "brief",
        "claim_audit": {
            "claims": [
                {"section": "1. Quantum processors", "claim": "bad claim", "status": "uncited"}
            ]
        },
        "report_evaluation": {
            "revise_sections": [0],
            "issues": ["weak grounding"],
            "suggestions": "Add citations",
        },
        "revision_rounds": 0,
    }
    captured = []

    def fake_invoke(messages):
        captured.append(messages)
        return fake_llm.invoke.return_value

    fake_llm.invoke.side_effect = fake_invoke
    with patch("report_agent.evaluation_revision.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.revise_report_sections_node(state, settings)
    assert out["revision_rounds"] == 1
    assert out["usage"]["total_tokens"] == 110
    assert len(out["sections"]) == 2
    assert out["sections"][0]["body"] == improved.strip()
    assert out["sections"][1]["body"] == _uncited_sections()[1]["body"]
    prompt = next(m.content for m in captured[0] if isinstance(m, HumanMessage))
    assert "PACKET ZERO" in prompt
    assert "bad claim" in prompt
    assert "Add citations" in prompt
    assert out["errors"] == []


def test_revise_rejects_invalid_body_and_keeps_original():
    settings = _settings()
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = FakeResp("too short")
    state = {
        "topic": "quantum",
        "outline": {
            "report_title": "Quantum Report",
            "sections": [{"heading": "1. Quantum processors", "objective": "o", "key_points": ["p"]}],
        },
        "sections": _uncited_sections(),
        "sources": SUPPORTED_SOURCES,
        "section_packets": {"0": "PACKET ZERO"},
        "research_brief": "brief",
        "report_evaluation": {"revise_sections": [0], "suggestions": "fix"},
        "revision_rounds": 0,
    }
    with patch("report_agent.evaluation_revision.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.revise_report_sections_node(state, settings)
    assert out["revision_rounds"] == 1
    assert out["sections"][0]["body"] == _uncited_sections()[0]["body"]
    assert any("revision rejected" in e for e in out["errors"])


def test_revise_rejects_orphan_citations():
    settings = _settings()
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = FakeResp(" ".join(["word"] * 400) + " [S99]")
    state = {
        "topic": "quantum",
        "outline": {
            "report_title": "Quantum Report",
            "sections": [{"heading": "1. Quantum processors", "objective": "o", "key_points": ["p"]}],
        },
        "sections": _uncited_sections(),
        "sources": SUPPORTED_SOURCES,
        "section_packets": {"0": "PACKET ZERO"},
        "research_brief": "brief",
        "report_evaluation": {"revise_sections": [0], "suggestions": "fix"},
        "revision_rounds": 0,
    }
    with patch("report_agent.evaluation_revision.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.revise_report_sections_node(state, settings)
    assert out["sections"][0]["body"] == _uncited_sections()[0]["body"]
    assert any("[S99]" in e for e in out["errors"])


def test_route_after_evaluation_is_bounded():
    settings = _settings(evaluator_min_score=7.0, evaluator_max_revision_rounds=1)
    assert route_after_evaluation({"report_evaluation": {"enabled": False}}, settings) == "compile_report"
    assert route_after_evaluation(
        {"report_evaluation": {"enabled": False}}, settings, interactive=True
    ) == "human_review"
    assert route_after_evaluation(
        {"report_evaluation": {"enabled": True, "score": 6.0, "revise_sections": [0]}, "revision_rounds": 0},
        settings,
    ) == "revise_sections"
    assert route_after_evaluation(
        {"report_evaluation": {"enabled": True, "score": 6.0, "revise_sections": [0]}, "revision_rounds": 1},
        settings,
    ) == "compile_report"
    assert route_after_evaluation(
        {"report_evaluation": {"enabled": True, "score": 8.0, "revise_sections": [0]}, "revision_rounds": 0},
        settings,
    ) == "compile_report"
    assert route_after_evaluation(
        {"report_evaluation": {"enabled": True, "score": 8.0, "revise_sections": [0]}, "revision_rounds": 0},
        settings,
        interactive=True,
    ) == "human_review"
    assert route_after_evaluation(
        {"report_evaluation": {"enabled": True, "score": 8.0, "revise_sections": [0], "needs_revision": True}, "revision_rounds": 0},
        settings,
    ) == "revise_sections"
    assert route_after_evaluation(
        {"report_evaluation": {"enabled": True, "score": 6.0, "revise_sections": [0], "needs_revision": False}, "revision_rounds": 0},
        settings,
    ) == "compile_report"
    assert route_after_evaluation(
        {"report_evaluation": {"enabled": True, "score": 6.0, "revise_sections": []}, "revision_rounds": 0},
        settings,
    ) == "compile_report"
    assert route_after_evaluation(
        {
            "report_evaluation": {"enabled": True, "score": 6.0, "revise_sections": [0]},
            "revision_rounds": 0,
            "final_review_completed": True,
        },
        settings,
        interactive=True,
    ) == "compile_report"


def test_graph_includes_evaluator_and_revision_nodes():
    for interactive in (False, True):
        graph = build_report_graph(_settings(), interactive=interactive)
        assert "evaluate_report" in graph.nodes
        assert "revise_sections" in graph.nodes
        assert "compile_report" in graph.nodes


def test_compile_refreshes_evaluation_with_final_diagnostics():
    settings = _settings()
    state = {
        "topic": "quantum",
        "outline": {"report_title": "Quantum Report", "sections": []},
        "sections": [
            {
                "heading": "1. Quantum processors",
                "body": "Uncited prose about quantum processors without citations.",
                "index": 0,
            }
        ],
        "sources": SUPPORTED_SOURCES,
        "errors": [],
        "report_evaluation": {
            "enabled": True,
            "score": 8.5,
            "llm_score": 7.0,
            "rubric": {"score": 8.5, "grade": "B"},
            "diagnostic_count": 0,
        },
    }
    with patch.object(compile_persist, "render_markdown", return_value="# Report\n"), patch.object(
        compile_persist, "write_report_files", return_value=["out/report.md"]
    ):
        out = nodes.compile_report_node(state, settings)
    evaluation = out["report_evaluation"]
    assert evaluation["diagnostic_count"] == len(state["errors"]) + len(out["errors"])
    assert evaluation["score"] == evaluation["rubric"]["score"]
    assert evaluation["score"] != 8.5
    assert evaluation["llm_score"] == 7.0


def test_compile_clears_revision_flags_after_final_review_edit_refresh():
    settings = _settings()
    state = {
        "topic": "quantum",
        "outline": {"report_title": "Quantum Report", "sections": []},
        "sections": [
            {
                "heading": "1. Quantum processors",
                "body": "Reviewer-edited uncited claim.",
                "index": 0,
                "human_edited": True,
                "human_reviewed": True,
            }
        ],
        "sources": SUPPORTED_SOURCES,
        "errors": [],
        "final_review_completed": True,
        "review_refresh_required": True,
        "report_evaluation": {
            "enabled": True,
            "score": 5.5,
            "llm_score": 6.0,
            "needs_revision": True,
            "revise_sections": [0],
            "rubric": {"score": 5.5, "grade": "F"},
            "diagnostic_count": 0,
        },
    }
    with patch.object(compile_persist, "render_markdown", return_value="# Report\n"), patch.object(
        compile_persist, "write_report_files", return_value=["out/report.md"]
    ):
        out = nodes.compile_report_node(state, settings)
    evaluation = out["report_evaluation"]
    assert evaluation["needs_revision"] is False
    assert evaluation["revise_sections"] == []
    assert evaluation["post_review_revision_skipped"] is True
    assert evaluation["score"] == evaluation["rubric"]["score"]


def test_compile_does_not_mark_skip_when_no_pending_revision_after_edit_refresh():
    settings = _settings()
    state = {
        "topic": "quantum",
        "outline": {"report_title": "Quantum Report", "sections": []},
        "sections": [
            {
                "heading": "1. Quantum processors",
                "body": "Reviewer-edited supported claim [S1].",
                "index": 0,
                "human_edited": True,
                "human_reviewed": True,
            }
        ],
        "sources": SUPPORTED_SOURCES,
        "errors": [],
        "final_review_completed": True,
        "review_refresh_required": True,
        "report_evaluation": {
            "enabled": True,
            "score": 8.0,
            "llm_score": 8.0,
            "needs_revision": False,
            "revise_sections": [],
            "rubric": {"score": 8.0, "grade": "B"},
            "diagnostic_count": 0,
        },
    }
    with patch.object(compile_persist, "render_markdown", return_value="# Report\n"), patch.object(
        compile_persist, "write_report_files", return_value=["out/report.md"]
    ):
        out = nodes.compile_report_node(state, settings)
    evaluation = out["report_evaluation"]
    assert evaluation["needs_revision"] is False
    assert evaluation["revise_sections"] == []
    assert "post_review_revision_skipped" not in evaluation


def test_render_markdown_includes_quality_evaluation_footer():
    state = {
        "topic": "T",
        "outline": {"report_title": "Report", "sections": []},
        "sections": [],
        "summary": "S",
        "sources": [],
        "errors": [],
        "usage": {},
        "report_evaluation": {"enabled": True, "score": 7.5, "min_score": 7.0},
        "revision_rounds": 1,
    }
    md = render_markdown(state, Settings())
    assert "Quality evaluation: 7.50/10" in md
    assert "revision rounds: 1" in md


def test_parse_evaluator_response_rejects_non_finite_scores_and_bool_flags():
    settings = _settings()
    assert _parse_evaluator_response({"score": float("nan")}, 3, settings) is None
    assert _parse_evaluator_response({"score": float("inf")}, 3, settings) is None
    assert _parse_evaluator_response({"score": True}, 3, settings) is None
    assert _parse_evaluator_response({"score": False}, 3, settings) is None
    parsed = _parse_evaluator_response(
        {
            "score": 8.0,
            "issues": [],
            "revise_sections": [True, False, 2],
            "suggestions": "",
        },
        3,
        settings,
    )
    assert parsed is not None
    assert parsed["score"] == 8.0
    assert parsed["revise_sections"] == [2]
    assert parsed["issues"] == []


def test_evaluator_falls_back_on_non_finite_score():
    settings = _settings()
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = FakeResp(
        '{"score": NaN, "issues": [], "revise_sections": [], "suggestions": ""}',
        {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
    )
    state = cast(
        ReportState,
        {
            "topic": "quantum",
            "outline": {"report_title": "Quantum Report", "sections": []},
            "sections": _supported_sections(),
            "summary": "",
            "sources": SUPPORTED_SOURCES,
            "errors": [],
        },
    )
    with patch("report_agent.evaluation_revision.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.evaluate_report_node(state, settings)
    ev = out["report_evaluation"]
    assert ev["status"] == "fallback"
    assert ev["llm_score"] is None
    assert ev["llm_advisory_score"] is None
    assert out["usage"]["total_tokens"] == 30
    assert any("invalid JSON" in err for err in out["errors"])
