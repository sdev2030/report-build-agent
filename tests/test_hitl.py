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

from typing import cast
from unittest.mock import MagicMock, patch

from langgraph.graph import END
from langgraph.types import Command
import report_agent.graph as graph_mod

from report_agent import cli, nodes
from report_agent.config import Settings
from tests.helpers import settings_factory as _settings
from report_agent.graph import build_report_graph, route_after_review
from report_agent.nodes import human_review_node
from report_agent.report import render_markdown
from report_agent.state import ReportState, _merge_sections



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

    def test_final_review_gate_edges(self):
        interactive_graph = build_report_graph(_settings(), interactive=True)
        interactive_edges = {
            (edge.source, edge.target) for edge in interactive_graph.get_graph().edges
        }
        assert ("write_section", "synthesize_summary") in interactive_edges
        assert ("evaluate_report", "human_review") in interactive_edges
        assert ("human_review", "synthesize_summary") in interactive_edges
        assert ("human_review", "compile_report") in interactive_edges
        assert ("human_review", "__end__") in interactive_edges
        assert ("compile_report", "persist_report") in interactive_edges

        default_graph = build_report_graph(_settings(), interactive=False)
        default_edges = {
            (edge.source, edge.target) for edge in default_graph.get_graph().edges
        }
        assert ("write_section", "synthesize_summary") in default_edges
        assert ("compile_report", "persist_report") in default_edges
        assert not any(
            src == "human_review" or dst == "human_review"
            for src, dst in default_edges
        )


class TestHumanReviewNode:
    def test_approve_sets_no_sections(self):
        state = {
            "sections": SECTIONS,
            "outline": {"report_title": "T"},
            "summary": "Summary.",
            "report_evaluation": {"score": 8.5},
            "revision_rounds": 1,
            "claim_audit": {
                "metrics": {"evidence_coverage": 0.8},
                "issues": [],
                "semantic_verification": {"status": "llm"},
            },
        }
        with patch("report_agent.summary_review.interrupt", return_value={"action": "approve"}):
            out = human_review_node(state)
        assert out["review_feedback"] == ""
        assert "sections" not in out
        assert out["review_metadata"]["action"] == "approve"
        assert out["review_metadata"]["approved"] is True
        assert out["review_metadata"]["edited_indices"] == []
        assert out["review_metadata"]["stage"] == "final"
        assert out["review_metadata"]["evaluation_score_at_review"] == 8.5
        assert out["review_metadata"]["revision_rounds_at_review"] == 1
        assert out["final_review_completed"] is True
        assert out["review_refresh_required"] is False

    def test_approve_with_feedback(self):
        state = {"sections": SECTIONS, "outline": {}}
        with patch(
            "report_agent.summary_review.interrupt",
            return_value={"action": "approve", "feedback": "looks good overall"},
        ):
            out = human_review_node(state)
        assert out["review_feedback"] == "looks good overall"
        assert "sections" not in out

    def test_edit_replaces_section_by_index(self):
        state = {"sections": SECTIONS, "outline": {}}
        decision = {
            "action": "edit",
            "sections": [{"index": 1, "body": "new B body"}],
        }
        with patch("report_agent.summary_review.interrupt", return_value=decision):
            out = human_review_node(state)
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
        assert out["review_metadata"]["stage"] == "final"
        assert out["final_review_completed"] is True
        assert out["review_refresh_required"] is True

    def test_non_dict_decision_fails_closed(self):
        state = cast(ReportState, {"sections": SECTIONS, "outline": {}})
        with patch("report_agent.summary_review.interrupt", return_value="approve"):
            out = human_review_node(state)
        assert out["review_feedback"] == ""
        assert out["review_rejected"] is True
        assert "sections" not in out
        assert out["final_review_completed"] is False
        assert out["review_refresh_required"] is False
        assert out["review_metadata"]["action"] == "invalid"
        assert out["review_metadata"]["approved"] is False
        assert out["review_metadata"]["rejected"] is True
        assert any("payload was not an object" in e for e in out["errors"])

    def test_reject_terminates_with_flag(self):
        state = {"sections": SECTIONS, "outline": {}}
        with patch(
            "report_agent.summary_review.interrupt",
            return_value={"action": "reject", "feedback": "needs work"},
        ):
            out = human_review_node(state)
        assert out["review_rejected"] is True
        assert out["final_review_completed"] is False
        assert out["review_refresh_required"] is False
        assert out["review_feedback"] == "needs work"
        assert "sections" not in out
        assert any("rejected" in e for e in out["errors"])
        assert out["review_metadata"]["approved"] is False
        assert out["review_metadata"]["rejected"] is True

    def test_unknown_action_fails_closed(self):
        state = {"sections": SECTIONS, "outline": {}}
        with patch("report_agent.summary_review.interrupt", return_value={"action": "bogus"}):
            out = human_review_node(state)
        assert out["review_rejected"] is True
        assert out["final_review_completed"] is False
        assert any("invalid action" in e for e in out["errors"])

    def test_non_dict_resume_payload_fails_closed(self):
        state = cast(ReportState, {"sections": SECTIONS, "outline": {}})
        for decision in (None, []):
            with patch(
                "report_agent.summary_review.interrupt", return_value=decision
            ):
                out = human_review_node(state)
            assert out["review_rejected"] is True
            assert out["final_review_completed"] is False
            assert out["review_metadata"]["action"] == "invalid"
            assert out["review_metadata"]["approved"] is False
            assert out["review_metadata"]["rejected"] is True
            assert any("payload was not an object" in e for e in out["errors"])

    def test_interrupt_payload_includes_evaluated_report_context(self):
        state = {
            "sections": SECTIONS,
            "outline": {"report_title": "T"},
            "summary": "Executive summary.",
            "report_evaluation": {"score": 7.4, "revise_sections": []},
            "revision_rounds": 2,
            "claim_audit": {
                "metrics": {"evidence_coverage": 0.75},
                "issues": ["weak section"],
                "semantic_verification": {"status": "llm"},
                "claims": [{"claim": "full claim list stays persisted"}],
            },
        }
        with patch(
            "report_agent.summary_review.interrupt", return_value={"action": "approve"}
        ) as mock_interrupt:
            human_review_node(state)
        payload = mock_interrupt.call_args[0][0]
        assert payload["type"] == "final_report_review"
        assert payload["stage"] == "final"
        assert payload["summary"] == "Executive summary."
        assert payload["report_evaluation"] == {"score": 7.4, "revise_sections": []}
        assert payload["revision_rounds"] == 2
        assert payload["claim_audit_summary"] == {
            "metrics": {"evidence_coverage": 0.75},
            "issues": ["weak section"],
            "issue_count": 1,
            "semantic_status": "llm",
        }
        assert payload["sections"] == SECTIONS
        assert "claims" not in payload["claim_audit_summary"]

    def test_review_payload_caps_claim_audit_issues(self):
        state = {
            "sections": SECTIONS,
            "outline": {"report_title": "T"},
            "claim_audit": {
                "metrics": {"evidence_coverage": 0.6},
                "issues": [f"issue {i}" for i in range(25)],
                "semantic_verification": {"status": "llm"},
            },
        }
        with patch(
            "report_agent.summary_review.interrupt", return_value={"action": "approve"}
        ) as mock_interrupt:
            human_review_node(state)
        payload = mock_interrupt.call_args[0][0]
        audit_summary = payload["claim_audit_summary"]
        assert audit_summary["issue_count"] == 25
        assert len(audit_summary["issues"]) == 20
        assert audit_summary["issues"][0] == "issue 0"
        assert audit_summary["issues"][-1] == "issue 19"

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
        with patch("report_agent.summary_review.interrupt", return_value=decision):
            out = human_review_node(state)
        assert out["sections"][1]["body"] == "new B"
        assert any("invalid section index" in e for e in out["errors"])
        assert any("unknown section index" in e for e in out["errors"])
        assert out["review_refresh_required"] is True

    def test_approve_with_section_edits_refreshes_summary_and_eval(self):
        state = {"sections": SECTIONS, "outline": {}}
        decision = {
            "action": "approve",
            "feedback": "looks good with one edit",
            "sections": [{"index": 1, "body": "approved edit"}],
        }
        with patch("report_agent.summary_review.interrupt", return_value=decision):
            out = human_review_node(state)
        assert out["review_metadata"]["action"] == "approve"
        assert out["review_metadata"]["approved"] is True
        assert out["review_metadata"]["edited_indices"] == [1]
        assert out["review_refresh_required"] is True
        assert out["final_review_completed"] is True
        assert out["sections"][1]["body"] == "approved edit"
        assert out["sections"][1]["human_edited"] is True

    def test_edit_without_valid_applied_edits_does_not_refresh(self):
        state = {"sections": SECTIONS, "outline": {}}
        decision = {
            "action": "edit",
            "sections": [{"index": 99, "body": "ignored"}],
        }
        with patch("report_agent.summary_review.interrupt", return_value=decision):
            out = human_review_node(state)
        assert out["review_metadata"]["edited_indices"] == []
        assert out["review_refresh_required"] is False
        assert out["final_review_completed"] is True

    def test_whitespace_only_section_edit_is_ignored(self):
        state = {"sections": SECTIONS, "outline": {}}
        decision = {
            "action": "edit",
            "sections": [{"index": 0, "body": "   "}],
        }
        with patch("report_agent.summary_review.interrupt", return_value=decision):
            out = human_review_node(state)
        assert out["review_metadata"]["edited_indices"] == []
        assert out["review_refresh_required"] is False
        assert "sections" not in out
        assert any("empty section body" in e for e in out["errors"])
        assert out["final_review_completed"] is True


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
    with patch("report_agent.evaluation_revision.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.evaluate_report_node(state, settings)
    ev = out["report_evaluation"]
    assert ev["protected_human_sections"] == [0]
    assert ev["revise_sections"] == [1]
    assert ev["needs_revision"] is True

    settings.revise_human_edits = True
    state["usage"] = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    with patch("report_agent.evaluation_revision.get_llm_with_fallback", return_value=fake_llm):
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
    with patch("report_agent.evaluation_revision.get_llm_with_fallback", return_value=fake_llm):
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
            "stage": "final",
            "feedback": "clarified timeline",
            "edited_indices": [1],
            "approved": True,
            "evaluation_score_at_review": 7.5,
            "revision_rounds_at_review": 2,
        },
    }
    md = render_markdown(state, Settings())
    assert "Human review: edit" in md
    assert "stage=final" in md
    assert "edited sections=[1]" in md
    assert "evaluation score at review=7.50/10" in md
    assert "revision rounds at review=2" in md
    assert "feedback: clarified timeline" in md


def test_route_after_review():
    assert route_after_review({"review_rejected": True}) == END
    assert route_after_review({"review_rejected": False}) == "compile_report"
    assert route_after_review({}) == "compile_report"
    assert (
        route_after_review({"review_rejected": False, "review_refresh_required": True})
        == "synthesize_summary"
    )


def _stub_final_review_nodes(monkeypatch):
    """Patch graph node functions to exercise final-review wiring hermetically."""

    def fake_research(state, settings=None):
        return {"research_brief": "brief", "sources": []}

    def fake_outline(state, settings=None):
        return {
            "outline": {
                "report_title": "T",
                "sections": [
                    {"heading": "1. A", "objective": "o", "key_points": ["p"]}
                ],
            }
        }

    def fake_retrieve(state, settings=None):
        return {"section_packets": {"0": "packet"}, "retrieval_trace": {}}

    def fake_write(state, settings=None, semaphore=None):
        return {"sections": [{"heading": "1. A", "body": "body", "index": 0}]}

    def fake_summary(state, settings=None):
        return {"summary": f"summary-round-{state.get('revision_rounds', 0)}"}

    def fake_evaluate(state, settings=None):
        rounds = int(state.get("revision_rounds") or 0)
        needs = rounds < 2
        return {
            "report_evaluation": {
                "enabled": True,
                "status": "llm",
                "score": 6.0 if needs else 8.0,
                "revise_sections": [0] if needs else [],
                "needs_revision": needs,
            }
        }

    def fake_revise(state, settings=None):
        return {"revision_rounds": int(state.get("revision_rounds") or 0) + 1}

    def fake_compile(state, settings=None):
        return {"report_markdown": "md"}

    def fake_persist(state, settings=None):
        return {"report_id": 1}

    monkeypatch.setattr(graph_mod, "research_node", fake_research)
    monkeypatch.setattr(graph_mod, "plan_outline_node", fake_outline)
    monkeypatch.setattr(graph_mod, "retrieve_evidence_node", fake_retrieve)
    monkeypatch.setattr(graph_mod, "write_section_node", fake_write)
    monkeypatch.setattr(graph_mod, "synthesize_summary_node", fake_summary)
    monkeypatch.setattr(graph_mod, "evaluate_report_node", fake_evaluate)
    monkeypatch.setattr(graph_mod, "revise_report_sections_node", fake_revise)
    monkeypatch.setattr(graph_mod, "compile_report_node", fake_compile)
    monkeypatch.setattr(graph_mod, "persist_report_node", fake_persist)


def _run_to_final_review(monkeypatch):
    _stub_final_review_nodes(monkeypatch)
    settings = Settings()
    settings.db_path = ""
    graph = build_report_graph(settings, interactive=True)
    cfg = {"configurable": {"thread_id": "hitl-final-review"}}
    pre_nodes = []
    payload = None
    for chunk in graph.stream({"topic": "T"}, cfg, stream_mode="updates"):
        if "__interrupt__" in chunk:
            payload = chunk["__interrupt__"][0].value
            break
        pre_nodes.extend(chunk.keys())
    assert payload is not None
    assert payload["stage"] == "final"
    return graph, cfg, pre_nodes, payload


def test_interactive_final_review_approve_runs_eval_before_review(monkeypatch):
    graph, cfg, pre_nodes, payload = _run_to_final_review(monkeypatch)
    assert pre_nodes == [
        "research",
        "plan_outline",
        "retrieve_evidence",
        "write_section",
        "synthesize_summary",
        "evaluate_report",
        "revise_sections",
        "synthesize_summary",
        "evaluate_report",
        "revise_sections",
        "synthesize_summary",
        "evaluate_report",
    ]
    assert payload["summary"] == "summary-round-2"
    assert payload["revision_rounds"] == 2

    post_nodes = []
    for chunk in graph.stream(
        Command(resume={"action": "approve"}), cfg, stream_mode="updates"
    ):
        post_nodes.extend(chunk.keys())
    assert post_nodes == ["human_review", "compile_report", "persist_report"]
    final = graph.get_state(cfg).values
    assert final.get("revision_rounds") == 2
    assert final.get("final_review_completed") is True


def test_interactive_final_review_edit_refreshes_summary_and_eval(monkeypatch):
    graph, cfg, _, _ = _run_to_final_review(monkeypatch)
    post_nodes = []
    for chunk in graph.stream(
        Command(
            resume={
                "action": "edit",
                "sections": [{"index": 0, "body": "reviewer-edited body"}],
            }
        ),
        cfg,
        stream_mode="updates",
    ):
        post_nodes.extend(chunk.keys())
    assert post_nodes == [
        "human_review",
        "synthesize_summary",
        "evaluate_report",
        "compile_report",
        "persist_report",
    ]
    assert "revise_sections" not in post_nodes
    final = graph.get_state(cfg).values
    assert final.get("final_review_completed") is True
    assert final.get("review_refresh_required") is True
    assert final.get("review_metadata", {}).get("edited_indices") == [0]


def test_interactive_final_review_reject_stops_without_compile(monkeypatch):
    graph, cfg, _, _ = _run_to_final_review(monkeypatch)
    post_nodes = []
    for chunk in graph.stream(
        Command(resume={"action": "reject"}), cfg, stream_mode="updates"
    ):
        post_nodes.extend(chunk.keys())
    assert post_nodes == ["human_review"]
    final = graph.get_state(cfg).values
    assert final.get("review_rejected") is True
    assert final.get("report_markdown") is None


def _review_payload(sections: list[dict]) -> dict:
    return {
        "type": "final_report_review",
        "stage": "final",
        "message": "Final review: evaluated report ready.",
        "sections": sections,
        "summary": "Executive summary text.",
        "report_evaluation": {
            "score": 7.5,
            "min_score": 7.0,
            "llm_score": 8.0,
            "issues": ["weak grounding"],
            "revise_sections": [0],
            "revision_rounds": 2,
        },
        "revision_rounds": 2,
        "claim_audit_summary": {
            "metrics": {"evidence_coverage": 0.7},
            "issues": ["evidence coverage below gate"],
            "semantic_status": "llm",
        },
    }


def test_cli_reject_returns_false_and_resumes_reject(monkeypatch):
    invoked = []

    class FakeGraph:
        def invoke(self, command, cfg):
            invoked.append(command.resume)

    answers = iter(["q"])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    sections = [{"heading": "A", "body": "body", "index": 0}]
    result = cli._interactive_review(_review_payload(sections), {}, FakeGraph())
    assert result is False
    assert invoked == [{"action": "reject"}]


class FakeStreamGraph:
    def __init__(self, chunks=None):
        self.streamed = []
        self.chunks = chunks or [
            {"human_review": {"review_metadata": {"action": "approve"}}},
            {"compile_report": {"report_markdown": "md"}},
            {"persist_report": {"report_id": 1}},
        ]

    def stream(self, inp, cfg, stream_mode=None):
        self.streamed.append(getattr(inp, "resume", inp))
        for chunk in self.chunks:
            yield chunk


def test_cli_approve_streams_and_announces_remaining_nodes(monkeypatch, capsys):
    graph = FakeStreamGraph()
    answers = iter(["a"])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    sections = [{"heading": "A", "body": "body", "index": 0}]
    result = cli._interactive_review(
        _review_payload(sections), {}, graph, quiet=False, interactive=True
    )
    assert result is True
    assert graph.streamed == [{"action": "approve"}]
    out = capsys.readouterr().out
    assert "FINAL HUMAN REVIEW" in out
    assert "Executive summary: Executive summary text." in out
    assert "Quality evaluation: 7.50/10" in out
    assert "Claim audit: semantic status=llm" in out
    assert "REVIEW" in out
    assert "COMPILE" in out


def test_cli_edit_streams_resume_with_body(monkeypatch, capsys):
    graph = FakeStreamGraph(
        chunks=[
            {"human_review": {"review_metadata": {"action": "edit"}}},
            {"synthesize_summary": {"summary": "S"}},
            {"evaluate_report": {"report_evaluation": {"score": 7.8}}},
            {"compile_report": {"report_markdown": "md"}},
            {"persist_report": {"report_id": 1}},
        ]
    )
    answers = iter(["e", "0", "new body", ""])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    sections = [{"heading": "A", "body": "old", "index": 0}]
    result = cli._interactive_review(
        _review_payload(sections), {}, graph, quiet=False, interactive=True
    )
    assert result is True
    assert graph.streamed == [
        {"action": "edit", "sections": [{"index": 0, "body": "new body"}]}
    ]
    out = capsys.readouterr().out
    assert "SUMMARY" in out
    assert "EVALUATE" in out
    assert "COMPILE" in out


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
