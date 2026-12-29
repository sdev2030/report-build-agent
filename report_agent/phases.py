"""Canonical phase ordering, API phase labels, and CLI progress labels."""

from __future__ import annotations

PHASES_BASE = (
    "research",
    "outline",
    "retrieval",
    "sections",
    "summary",
    "evaluate",
    "compile",
    "persist",
)
PHASES_INTERACTIVE = (
    "research",
    "outline",
    "retrieval",
    "sections",
    "summary",
    "evaluate",
    "review",
    "compile",
    "persist",
)

# Node name -> UI/task phase label.
PHASE_STEP = {
    "research": "research",
    "plan_outline": "outline",
    "retrieve_evidence": "retrieval",
    "write_section": "sections",
    "human_review": "review",
    "synthesize_summary": "summary",
    "evaluate_report": "evaluate",
    "revise_sections": "revise",
    "compile_report": "compile",
    "persist_report": "persist",
}

PHASE_LABELS_NON_INTERACTIVE = {
    "research": "[1/8] RESEARCH - ReAct agent with web tools",
    "plan_outline": "[2/8] OUTLINE",
    "retrieve_evidence": "[3/8] RETRIEVAL - section queries + evidence packets",
    "write_section": "[4/8] SECTIONS (written in parallel)",
    "synthesize_summary": "[5/8] EXECUTIVE SUMMARY",
    "evaluate_report": "[6/8] REPORT EVALUATOR",
    "revise_sections": "[6.5/8] REVISION - rewriting flagged sections",
    "compile_report": "[7/8] COMPILE & WRITE FILES",
    "persist_report": "[8/8] PERSIST (database)",
}

PHASE_LABELS_INTERACTIVE = {
    "research": "[1/9] RESEARCH   - ReAct agent with web tools",
    "plan_outline": "[2/9] OUTLINE    - planning section structure",
    "retrieve_evidence": "[3/9] RETRIEVAL  - section evidence packets",
    "write_section": "[4/9] SECTIONS   - writing sections (parallel)",
    "synthesize_summary": "[5/9] SUMMARY    - writing executive summary",
    "evaluate_report": "[6/9] EVALUATE   - report-level quality gate",
    "revise_sections": "[6.5/9] REVISION - rewriting flagged sections",
    "human_review": "[7/9] REVIEW     - final human review (interactive)",
    "compile_report": "[8/9] COMPILE    - assembling final report",
    "persist_report": "[9/9] PERSIST    - saving to database",
}
