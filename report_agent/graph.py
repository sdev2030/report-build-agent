"""Graph wiring: build the report-generation LangGraph pipeline.

    START -> research -> plan_outline -> retrieve_evidence --fan-out-->
            write_section (x N, parallel Send tasks) -> synthesize_summary ->
            compile_report -> persist_report -> END

`research` internally runs a ReAct sub-agent (LLM + web tools). The outline
decomposes each section into retrieval queries; `retrieve_evidence` enriches
the source ledger and builds a grounded evidence packet per section. Section
writing is parallel: `route_after_outline` returns one `Send` task per outline
section carrying its packet; all tasks run concurrently (capped by an optional
`threading.Semaphore`), each task merges its section into the shared `sections`
channel via the index-aware reducer, and the downstream edge to
`synthesize_summary` fires exactly once after every task completes. Outline
order is restored at render time via `report.order_sections` (each section
carries its outline `index`).

An optional `persist_report` node stores the finished report in SQLite
(best effort; failures are recorded in `state["errors"]`, never fatal).
"""

from __future__ import annotations

import threading
from functools import partial

from langgraph.checkpoint.memory import MemorySaver

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from .config import Settings
from .nodes import (
    _run_budget_status,
    compile_report_node,
    evaluate_report_node,
    human_review_node,
    persist_report_node,
    plan_outline_node,
    research_node,
    retrieve_evidence_node,
    revise_report_sections_node,
    synthesize_summary_node,
    write_section_node,
)
from .state import ReportState


def section_semaphore(settings: Settings) -> threading.Semaphore | None:
    """Concurrency cap for parallel section writes; None = unbounded."""
    cap = settings.section_max_parallel
    if isinstance(cap, int) and cap > 0:
        return threading.Semaphore(cap)
    return None


def route_after_outline(state: ReportState, settings: Settings):
    """Fan out one `Send` task per outline section (parallel section writing).

    Each task's payload carries everything `write_section_node` needs, so the
    tasks are independent and can run in any order / concurrently. If the
    outline has no sections (should not happen — the planner always pads to
    the minimum) we skip straight to the summary.
    """
    outline = state.get("outline") or {}
    sections = outline.get("sections") or []
    if not sections:
        return "synthesize_summary"

    budget_reasons = _run_budget_status(state, settings)[0]
    topic = state.get("topic", "")
    title = outline.get("report_title") or topic
    brief = (state.get("research_brief") or "")[: settings.brief_char_budget]
    packets = state.get("section_packets") or {}
    word_min, word_max = settings.section_words
    headings = [str(s.get("heading") or "") for s in sections]

    sends = []
    for i, spec in enumerate(sections):
        packet = packets.get(str(i)) or packets.get(i) or brief
        sends.append(
            Send(
                "write_section",
                {
                    "topic": topic,
                    "report_title": title,
                    "idx": i,
                    "total": len(sections),
                    "spec": dict(spec),
                    "other_headings": [h for j, h in enumerate(headings) if j != i],
                    "brief": brief,
                    "packet": packet,
                    "word_min": word_min,
                    "word_max": word_max,
                    "sources": state.get("sources") or [],
                    "budget_reasons": budget_reasons,
                },
            )
        )
    return sends


def route_after_review(state: ReportState):
    """Terminate the graph if the reviewer rejected the report."""
    return END if state.get("review_rejected") else "synthesize_summary"


def route_after_evaluation(state: ReportState, settings: Settings):
    """Bounded evaluator loop: revise flagged sections or move to compile."""
    evaluation = state.get("report_evaluation") or {}
    if not evaluation.get("enabled") or evaluation.get("status") == "disabled":
        return "compile_report"
    score = float(evaluation.get("score", 10.0) or 0.0)
    targets = evaluation.get("revise_sections") or []
    rounds = int(state.get("revision_rounds") or 0)
    needs_revision = evaluation.get("needs_revision")
    if needs_revision is None:
        needs_revision = score < settings.evaluator_min_score
    if (
        bool(needs_revision)
        and targets
        and rounds < settings.evaluator_max_revision_rounds
    ):
        return "revise_sections"
    return "compile_report"


def build_report_graph(settings: Settings, *, interactive: bool = False):
    """Compile the report-generation graph for the given settings.

    When *interactive* is True the graph pauses after section-writing (before
    ``synthesize_summary``) so a human can review / edit the drafts before the
    final summary and compilation run.  The caller is responsible for
    resuming via ``graph.invoke(Command(resume=...), config)``.
    """
    graph = StateGraph(ReportState)
    graph.add_node("research", partial(research_node, settings=settings))
    graph.add_node("plan_outline", partial(plan_outline_node, settings=settings))
    graph.add_node(
        "write_section",
        partial(
            write_section_node,
            settings=settings,
            semaphore=section_semaphore(settings),
        ),
    )
    graph.add_node(
        "synthesize_summary", partial(synthesize_summary_node, settings=settings)
    )
    graph.add_node("compile_report", partial(compile_report_node, settings=settings))
    graph.add_node("persist_report", partial(persist_report_node, settings=settings))

    graph.add_node(
        "retrieve_evidence",
        partial(retrieve_evidence_node, settings=settings),
    )
    graph.add_node(
        "evaluate_report",
        partial(evaluate_report_node, settings=settings),
    )
    graph.add_node(
        "revise_sections",
        partial(revise_report_sections_node, settings=settings),
    )
    graph.add_edge(START, "research")
    graph.add_edge("research", "plan_outline")
    graph.add_edge("plan_outline", "retrieve_evidence")
    graph.add_conditional_edges(
        "retrieve_evidence",
        partial(route_after_outline, settings=settings),
        ["write_section", "synthesize_summary"],
    )
    if interactive:
        graph.add_node(
            "human_review", partial(human_review_node, settings=settings)
        )
        graph.add_edge("write_section", "human_review")
        graph.add_conditional_edges(
            "human_review",
            route_after_review,
            ["synthesize_summary", END],
        )
    else:
        graph.add_edge("write_section", "synthesize_summary")

    graph.add_edge("synthesize_summary", "evaluate_report")
    graph.add_conditional_edges(
        "evaluate_report",
        partial(route_after_evaluation, settings=settings),
        ["revise_sections", "compile_report"],
    )
    graph.add_edge("revise_sections", "synthesize_summary")
    graph.add_edge("compile_report", "persist_report")
    graph.add_edge("persist_report", END)
    return graph.compile(checkpointer=MemorySaver())
