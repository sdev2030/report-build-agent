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

from unittest.mock import MagicMock, patch

from langgraph.graph import END

from report_agent import cli, nodes
from report_agent.config import Settings
from report_agent.graph import build_report_graph, route_after_review
from report_agent.nodes import human_review_node
from report_agent.report import render_markdown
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
        assert out["review_metadata"]["action"] == "approve"
        assert out["review_metadata"]["approved"] is True
        assert out["review_metadata"]["edited_indices"] == []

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
        assert updated[0].get("human_reviewed") is True
        assert updated[0].get("human_edited") is not True
        assert updated[1]["human_edited"] is True
        assert updated[1]["human_reviewed"] is True
        assert out["review_metadata"]["action"] == "edit"
        assert out["review_metadata"]["edited_indices"] == [1]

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
        assert out["review_metadata"]["approved"] is False
        assert out["review_metadata"]["rejected"] is True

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


class FakeResp:
    def __init__(self, content: str):
        self.content = content
        self.usage_metadata = {}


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


def test_evaluator_protects_human_edited_sections_from_revision_flags():
    settings = Settings()
    settings.db_path = ""
    settings.evaluator_enabled = True
    sections = [
        {
            "heading": "1. Edited",
            "body": "Uncited reviewer-edited prose about quantum processors without citations.",
            "index": 0,
            "human_edited": True,
            "human_reviewed": True,
        },
        {
            "heading": "2. Draft",
            "body": "Uncited drafted prose about quantum outlook without citations.",
            "index": 1,
        },
    ]
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = FakeResp(
        '{"score": 9.0, "issues": [], "revise_sections": [], "suggestions": ""}'
    )
    state = {
        "topic": "quantum",
        "outline": {"report_title": "Quantum Report", "sections": []},
        "sections": sections,
        "summary": "summary",
        "sources": SUPPORTED_SOURCES,
    }
    with patch("report_agent.nodes.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.evaluate_report_node(state, settings)
    ev = out["report_evaluation"]
    assert ev["protected_human_sections"] == [0]
    assert ev["revise_sections"] == [1]
    assert ev["needs_revision"] is True

    settings.revise_human_edits = True
    state["usage"] = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    with patch("report_agent.nodes.get_llm_with_fallback", return_value=fake_llm):
        out2 = nodes.evaluate_report_node(state, settings)
    assert out2["report_evaluation"]["protected_human_sections"] == []
    assert out2["report_evaluation"]["revise_sections"] == [0, 1]


def test_revision_skips_human_edited_section_and_records_revision_provenance():
    settings = Settings()
    settings.db_path = ""
    settings.evaluator_max_sections_to_revise = 2
    improved = " ".join(["grounded"] * 400) + " [S1]"
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = FakeResp(improved)
    sections = [
        {
            "heading": "1. Edited",
            "body": "Reviewer-edited body that must stay unchanged.",
            "index": 0,
            "human_edited": True,
            "human_reviewed": True,
        },
        {
            "heading": "2. Draft",
            "body": "Drafted body that may be revised automatically.",
            "index": 1,
        },
    ]
    state = {
        "topic": "quantum",
        "outline": {
            "report_title": "Quantum Report",
            "sections": [
                {"heading": "1. Edited", "objective": "o", "key_points": ["p"]},
                {"heading": "2. Draft", "objective": "o2", "key_points": ["p2"]},
            ],
        },
        "sections": sections,
        "sources": SUPPORTED_SOURCES,
        "section_packets": {"0": "PACKET ZERO", "1": "PACKET ONE"},
        "research_brief": "brief",
        "report_evaluation": {
            "revise_sections": [0, 1],
            "issues": ["weak grounding"],
            "suggestions": "Add citations",
        },
        "revision_rounds": 0,
    }
    with patch("report_agent.nodes.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.revise_report_sections_node(state, settings)
    assert fake_llm.invoke.call_count == 1
    assert out["sections"][0]["body"] == sections[0]["body"]
    assert out["sections"][0]["human_edited"] is True
    assert out["sections"][1]["body"] == improved.strip()
    assert out["sections"][1]["revised_by"] == "auto_revision"
    assert out["sections"][1]["revision_round"] == 1
    assert any("revision skipped human-edited section(s) [0]" in e for e in out["errors"])


def test_render_markdown_records_human_review_provenance():
    state = {
        "topic": "T",
        "outline": {"report_title": "Report", "sections": []},
        "sections": [],
        "summary": "S",
        "sources": [],
        "errors": [],
        "review_metadata": {
            "action": "edit",
            "feedback": "clarified timeline",
            "edited_indices": [1],
            "approved": True,
        },
    }
    md = render_markdown(state, Settings())
    assert "Human review: edit" in md
    assert "edited sections=[1]" in md
    assert "feedback: clarified timeline" in md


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


class FakeStreamGraph:
    def __init__(self):
        self.streamed = []

    def stream(self, inp, cfg, stream_mode=None):
        self.streamed.append(getattr(inp, "resume", inp))
        yield {"synthesize_summary": {"summary": "S"}}
        yield {"compile_report": {"report_markdown": "md"}}


def test_cli_approve_streams_and_announces_remaining_nodes(monkeypatch, capsys):
    graph = FakeStreamGraph()
    answers = iter(["a"])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    sections = [{"heading": "A", "body": "body", "index": 0}]
    result = cli._interactive_review(
        sections, {}, graph, quiet=False, interactive=True
    )
    assert result is True
    assert graph.streamed == [{"action": "approve"}]
    assert "SUMMARY" in capsys.readouterr().out


def test_cli_edit_streams_resume_with_body(monkeypatch, capsys):
    graph = FakeStreamGraph()
    answers = iter(["e", "0", "new body", ""])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    sections = [{"heading": "A", "body": "old", "index": 0}]
    result = cli._interactive_review(
        sections, {}, graph, quiet=False, interactive=True
    )
    assert result is True
    assert graph.streamed == [
        {"action": "edit", "sections": [{"index": 0, "body": "new body"}]}
    ]
    assert "SUMMARY" in capsys.readouterr().out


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
