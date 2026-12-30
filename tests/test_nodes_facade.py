"""Regression tests for the report_agent.nodes compatibility facade."""

from __future__ import annotations

import ast
from pathlib import Path

from report_agent import graph, nodes

REQUIRED_EXPORTS = {
    "research_node",
    "plan_outline_node",
    "retrieve_evidence_node",
    "write_section_node",
    "human_review_node",
    "synthesize_summary_node",
    "evaluate_report_node",
    "revise_report_sections_node",
    "compile_report_node",
    "persist_report_node",
    "_run_budget_status",
    "brief_excerpt",
    "ordered_sections",
    "revision_rounds",
    "_critic_maybe_retry",
    "_settings_snapshot",
    "_split_output_paths",
    "fallback_outline",
    "normalize_outline",
    "build_section_packets",
    "_select_salient_sentences",
    "_strip_leading_section_heading",
    "_clean_section_body",
}

GRAPH_IMPORTS = {
    "research_node",
    "plan_outline_node",
    "retrieve_evidence_node",
    "write_section_node",
    "human_review_node",
    "synthesize_summary_node",
    "evaluate_report_node",
    "revise_report_sections_node",
    "compile_report_node",
    "persist_report_node",
    "_run_budget_status",
    "brief_excerpt",
    "revision_rounds",
}


def test_nodes_facade_exports_required_names():
    exported = set(getattr(nodes, "__all__", ()))
    assert REQUIRED_EXPORTS <= exported
    assert all(hasattr(nodes, name) for name in exported)


def test_graph_imports_resolve_from_facade():
    assert all(hasattr(graph, name) for name in GRAPH_IMPORTS)


def test_nodes_facade_contains_no_stage_implementations():
    path = Path(__file__).resolve().parent.parent / "report_agent" / "nodes.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    implementations = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    assert implementations == []
    assert any(
        isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "__all__"
            for target in node.targets
        )
        for node in tree.body
    )
