"""Pipeline node compatibility facade.

All node implementations live in concern modules; nodes.py re-exports the public
names used by graph.py, CLI/API callers, and existing tests.
"""

from __future__ import annotations

from .compile_persist import (
    _settings_snapshot,
    _split_output_paths,
    compile_report_node,
    persist_report_node,
)
from .evaluation_revision import (
    _deterministic_evaluation,
    evaluate_report_node,
    revise_report_sections_node,
)
from .outline import fallback_outline, normalize_outline
from .research_outline import plan_outline_node, research_node
from .retrieval_drafting import (
    _critic_maybe_retry,
    retrieve_evidence_node,
    write_section_node,
)
from .retrieval_helpers import build_section_packets
from .stage_utils import (
    _note,
    _run_budget_status,
    _say,
    brief_excerpt,
    ordered_sections,
    revision_rounds,
)
from .summary_helpers import (
    _build_summary_digest,
    _deterministic_summary_fallback,
    _select_salient_sentences,
)
from .summary_review import human_review_node, synthesize_summary_node
from .writing_helpers import (
    _clean_section_body,
    _strip_leading_section_heading,
)

__all__ = [
    "_settings_snapshot",
    "_split_output_paths",
    "compile_report_node",
    "persist_report_node",
    "_deterministic_evaluation",
    "evaluate_report_node",
    "revise_report_sections_node",
    "fallback_outline",
    "normalize_outline",
    "plan_outline_node",
    "research_node",
    "retrieve_evidence_node",
    "write_section_node",
    "_critic_maybe_retry",
    "build_section_packets",
    "_note",
    "_run_budget_status",
    "_say",
    "brief_excerpt",
    "ordered_sections",
    "revision_rounds",
    "_build_summary_digest",
    "_deterministic_summary_fallback",
    "_select_salient_sentences",
    "human_review_node",
    "synthesize_summary_node",
    "_clean_section_body",
    "_strip_leading_section_heading",
]
