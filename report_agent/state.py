"""Typed state shared across the report-generation graph.

`sections` uses an index-aware merge reducer so that parallel `Send` fan-out
tasks each contribute one section (appended), while a HITL resume can replace
sections in-place by index.  `output_paths` and `errors` use append-only
reducers (`operator.add`).
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


def _merge_sections(existing: list, incoming: list) -> list:
    """Merge sections by their `index` key.

    - During parallel fan-out each task contributes a section with a unique
      index → they accumulate.
    - During HITL resume the full list is sent back; entries with a matching
      index **replace** the existing entry, new indices are appended.
    """
    if not incoming:
        return existing or []
    if not existing:
        return list(incoming)
    by_index: dict[int, dict] = {s.get("index", i): s for i, s in enumerate(existing)}
    for s in incoming:
        idx = s.get("index")
        key = idx if isinstance(idx, int) else len(by_index)
        by_index[key] = s
    return [by_index[k] for k in sorted(by_index)]


def _merge_usage(left: dict, right: dict) -> dict:
    """Reducer that sums token-usage counters across parallel tasks."""
    merged = dict(left or {})
    for key, val in (right or {}).items():
        merged[key] = merged.get(key, 0) + int(val or 0)
    return merged


class Source(TypedDict, total=False):
    """A web source registered by the research tools.

    ``read_state`` tracks whether the source was only discovered in search
    results, partially read (truncated), fully retrieved via web_fetch, or
    unavailable. ``evidence`` holds verbatim fetched page text used by the
    claim-level grounding gate.
    """

    id: int
    title: str
    url: str
    snippet: str
    read_state: str
    evidence: str


class OutlineSection(TypedDict, total=False):
    """One section of the report outline."""

    heading: str
    objective: str
    key_points: list[str]
    queries: list[str]


class Outline(TypedDict, total=False):
    """Planned report structure."""

    report_title: str
    sections: list[OutlineSection]


class SectionDraft(TypedDict, total=False):
    """A written section.

    `index` is the position of this section in the outline; it is written by
    the parallel writer (each `Send` task) and used to restore outline order
    after the fan-out completes. Human review provenance and revision metadata
    are preserved on the section draft.
    """

    heading: str
    body: str
    index: int
    human_reviewed: bool
    human_edited: bool
    revised_by: str
    revision_round: int


class ReportState(TypedDict, total=False):
    # inputs
    topic: str
    run_started_at: float  # epoch timestamp of run start for deadline guards
    # research stage
    research_brief: str
    sources: list[Source]
    # outline stage
    outline: Outline
    # writing stage (index-merged; filled by parallel Send fan-out)
    sections: Annotated[list[SectionDraft], _merge_sections]
    # compilation
    summary: str
    report_markdown: str
    output_paths: Annotated[list[str], operator.add]
    report_id: int  # database row id once persisted (absent when disabled)
    claim_audit: dict  # deterministic claim/evidence grounding audit
    section_packets: dict  # per-section evidence packets keyed by section index
    retrieval_trace: dict  # retrieval query/fetch/packet trace metadata
    report_evaluation: dict  # report-level evaluator result
    revision_rounds: int  # bounded revision rounds completed
    # diagnostics (append-only)
    errors: Annotated[list[str], operator.add]
    # cumulative LLM token usage across all nodes/tasks
    usage: Annotated[dict, _merge_usage]
    # human-in-the-loop: final review after evaluation/revision loop
    review_feedback: str
    review_rejected: bool
    review_metadata: dict  # recorded reviewer action/edits/approval provenance
    final_review_completed: bool  # True after reviewer approves/edits final evaluated report
    review_refresh_required: bool  # True when reviewer edits require summary/evaluation refresh
