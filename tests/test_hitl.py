"""Tests for human-in-the-loop (HITL) review.

Covers:
- graph structure: `interactive=True` adds the `human_review` node, the default
  graph does not.
- `human_review_node` decision handling (approve / edit / reject) with a
  mocked `interrupt()`.
- the `_merge_sections` reducer replacing sections in place by index on
  HITL resume.
"""

from __future__ import annotations

from unittest.mock import patch

from langgraph.graph import END

from report_agent import cli
from report_agent.config import Settings
from report_agent.graph import build_report_graph, route_after_review
from report_agent.nodes import human_review_node
from report_agent.state import _merge_sections


def _settings() -> Settings:
    s = Settings()
    s.db_path = ""
    return s


SECTIONS = [
    {"heading": "1. Background", "body": "original A", "index": 0},
    {"heading": "2. Core", "body": "original B", "index": 1},
    {"heading": "3. Risks", "body": "original C", "index": 2},
]


class TestGraphStructure:
    def test_default_graph_has_no_human_review(self):
        graph = build_report_graph(_settings(), interactive=False)
        assert "human_review" not in graph.nodes

    def test_interactive_graph_has_human_review(self):
        graph = build_report_graph(_settings(), interactive=True)
        assert "human_review" in graph.nodes

    def test_core_nodes_present_in_both(self):
        for interactive in (False, True):
            graph = build_report_graph(_settings(), interactive=interactive)
            for name in (
                "research",
                "plan_outline",
                "retrieve_evidence",
                "write_section",
                "evaluate_report",
                "revise_sections",
                "synthesize_summary",
                "compile_report",
                "persist_report",
            ):
                assert name in graph.nodes, f"{name} missing (interactive={interactive})"


class TestHumanReviewNode:
    def test_approve_sets_no_sections(self):
        state = {"sections": SECTIONS, "outline": {"report_title": "T"}}
        with patch("report_agent.nodes.interrupt", return_value={"action": "approve"}):
            out = human_review_node(state, _settings())
        assert out["review_feedback"] == ""
        assert "sections" not in out

    def test_approve_with_feedback(self):
        state = {"sections": SECTIONS, "outline": {}}
        with patch(
            "report_agent.nodes.interrupt",
            return_value={"action": "approve", "feedback": "looks good overall"},
        ):
            out = human_review_node(state, _settings())
        assert out["review_feedback"] == "looks good overall"
        assert "sections" not in out

    def test_edit_replaces_section_by_index(self):
        state = {"sections": SECTIONS, "outline": {}}
        decision = {
            "action": "edit",
            "sections": [{"index": 1, "body": "new B body"}],
        }
        with patch("report_agent.nodes.interrupt", return_value=decision):
            out = human_review_node(state, _settings())
        assert "sections" in out
        updated = out["sections"]
        assert len(updated) == 3
        # index-1 body replaced, others untouched, order preserved
        assert updated[0]["body"] == "original A"
        assert updated[1]["body"] == "new B body"
        assert updated[2]["body"] == "original C"

    def test_non_dict_decision_is_safe(self):
        state = {"sections": SECTIONS, "outline": {}}
        with patch("report_agent.nodes.interrupt", return_value="approve"):
            out = human_review_node(state, _settings())
        assert out["review_feedback"] == ""
        assert out["review_rejected"] is False
        assert "sections" not in out

    def test_reject_terminates_with_flag(self):
        state = {"sections": SECTIONS, "outline": {}}
        with patch(
            "report_agent.nodes.interrupt",
            return_value={"action": "reject", "feedback": "needs work"},
        ):
            out = human_review_node(state, _settings())
        assert out["review_rejected"] is True
        assert out["review_feedback"] == "needs work"
        assert "sections" not in out
        assert any("rejected" in e for e in out["errors"])

    def test_unknown_action_fails_closed(self):
        state = {"sections": SECTIONS, "outline": {}}
        with patch("report_agent.nodes.interrupt", return_value={"action": "bogus"}):
            out = human_review_node(state, _settings())
        assert out["review_rejected"] is True
        assert any("invalid action" in e for e in out["errors"])

    def test_invalid_and_unknown_section_edits_are_reported(self):
        state = {"sections": SECTIONS, "outline": {}}
        decision = {
            "action": "edit",
            "sections": [
                {"index": "bad", "body": "x"},
                {"index": 99, "body": "ignored"},
                {"index": 1, "body": "new B"},
            ],
        }
        with patch("report_agent.nodes.interrupt", return_value=decision):
            out = human_review_node(state, _settings())
        assert out["sections"][1]["body"] == "new B"
        assert any("invalid section index" in e for e in out["errors"])
        assert any("unknown section index" in e for e in out["errors"])


def test_route_after_review():
    assert route_after_review({"review_rejected": True}) == END
    assert route_after_review({"review_rejected": False}) == "synthesize_summary"
    assert route_after_review({}) == "synthesize_summary"


def test_cli_reject_returns_false_and_resumes_reject(monkeypatch):
    invoked = []

    class FakeGraph:
        def invoke(self, command, cfg):
            invoked.append(command.resume)

    answers = iter(["q"])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    sections = [{"heading": "A", "body": "body", "index": 0}]
    result = cli._interactive_review(sections, {}, FakeGraph())
    assert result is False
    assert invoked == [{"action": "reject"}]


class TestMergeSectionsReducer:
    def test_hitl_resume_replaces_by_index(self):
        """On resume the full section list is merged back; matching indices
        replace in place, others keep their existing content."""
        existing = [
            {"heading": "1. A", "body": "old", "index": 0},
            {"heading": "2. B", "body": "old", "index": 1},
        ]
        incoming = [
            {"heading": "1. A", "body": "kept", "index": 0},
            {"heading": "2. B", "body": "edited by reviewer", "index": 1},
        ]
        merged = _merge_sections(existing, incoming)
        assert [s["body"] for s in merged] == ["kept", "edited by reviewer"]
        assert [s["index"] for s in merged] == [0, 1]

    def test_append_during_fanout(self):
        existing = [{"heading": "A", "body": "x", "index": 0}]
        incoming = [{"heading": "B", "body": "y", "index": 1}]
        merged = _merge_sections(existing, incoming)
        assert len(merged) == 2

    def test_empty_incoming_keeps_existing(self):
        merged = _merge_sections(SECTIONS, [])
        assert merged == SECTIONS

    def test_empty_existing_uses_incoming(self):
        merged = _merge_sections([], SECTIONS)
        assert merged == SECTIONS
