"""Typed state shared across the report-generation graph.

`sections`, `output_paths`, and `errors` use append-only reducers
(`operator.add`) so that nodes can emit partial updates safely — the property
the parallel section writer (LangGraph `Send` fan-out) relies on.

Sections are written in parallel, so completion order is nondeterministic:
each `SectionDraft` carries its outline `index` and consumers order sections
via `report.order_sections` (a stable sort on `index`).
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class Source(TypedDict, total=False):
    """A web source registered by the research tools."""

    id: int
    title: str
    url: str
    snippet: str


class OutlineSection(TypedDict, total=False):
    """One section of the report outline."""

    heading: str
    objective: str
    key_points: list[str]


class Outline(TypedDict, total=False):
    """Planned report structure."""

    report_title: str
    sections: list[OutlineSection]


class SectionDraft(TypedDict, total=False):
    """A written section.

    `index` is the position of this section in the outline; it is written by
    the parallel writer (each `Send` task) and used to restore outline order
    after the fan-out completes.
    """

    heading: str
    body: str
    index: int


class ReportState(TypedDict, total=False):
    # inputs
    topic: str
    # research stage
    research_brief: str
    sources: list[Source]
    # outline stage
    outline: Outline
    # writing stage (append-only; filled by parallel Send fan-out)
    sections: Annotated[list[SectionDraft], operator.add]
    # compilation
    summary: str
    report_markdown: str
    output_paths: Annotated[list[str], operator.add]
    report_id: int  # database row id once persisted (absent when disabled)
    # diagnostics (append-only)
    errors: Annotated[list[str], operator.add]
