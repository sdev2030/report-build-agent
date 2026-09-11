"""Pipeline node functions for the report generation graph.

Each node is a plain function `(state, settings, ...extra) -> partial_state`
and is wired into the graph in `graph.py` via `functools.partial`. Nodes never
raise on LLM/network failures — they degrade gracefully and log to
`state["errors"]` so the pipeline always produces a report.

Section writing is parallel: `graph.route_after_outline` fans out one
`Send` task per outline section, so `write_section_node` receives its inputs
from the per-task Send payload (`idx`, `spec`, `other_headings`, `brief`, …)
rather than from shared state. A `threading.Semaphore` (optional) caps the
number of in-flight section LLM calls.
"""

from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from . import prompts
from .citations import SourceRegistry
from .config import Settings
from .json_utils import extract_json
from .llm import content_text, get_llm
from .persistence import ReportStore
from .report import order_sections, render_markdown, report_title, write_report_files
from .state import ReportState
from .tools import make_research_tools


def _say(msg: str) -> None:
    print(f"    {msg}", flush=True)


def _note(errors: list, msg: str) -> None:
    """Append an error to state and surface it on the console immediately."""
    errors.append(msg)
    _say(f"note: {msg}")


# ---------------------------------------------------------------------------
# 1) Research (ReAct sub-agent)
# ---------------------------------------------------------------------------


def research_node(state: ReportState, settings: Settings) -> dict:
    """Run the ReAct research agent; capture its final brief + registered sources.

    Uses a *per-run* `SourceRegistry` (via `make_research_tools`) so concurrent
    pipeline runs never share or clobber each other's `[S#]` source ids.
    """
    topic = state.get("topic", "")
    errors: list[str] = []
    registry = SourceRegistry()

    llm = get_llm(settings)
    agent = create_agent(
        llm,
        make_research_tools(registry, settings),
        system_prompt=SystemMessage(prompts.RESEARCH_SYSTEM),
    )

    _say(f"ReAct research starting: {topic!r}")
    started = time.time()
    last_brief: str | None = None
    tool_notes: list[str] = []  # (tool, short text) for the partial-brief rescue
    try:
        for update in agent.stream(
            {"messages": [HumanMessage(prompts.research_task(topic))]},
            config={"recursion_limit": settings.max_research_steps},
            stream_mode="updates",
        ):
            for _node_name, node_update in update.items():
                for m in node_update.get("messages") or []:
                    if isinstance(m, AIMessage) and m.tool_calls:
                        for tc in m.tool_calls:
                            _say(f"  -> tool {tc.get('name', '?')}: {str(tc.get('args', ''))[:110]}")
                    elif isinstance(m, ToolMessage):
                        note = str(m.content)[:800]
                        tool_notes.append(f"[{getattr(m, 'name', 'tool')}]: {note}")
                        _say(f"  <- {getattr(m, 'name', 'tool')}: {note[:90]}")
                    elif isinstance(m, AIMessage) and not m.tool_calls and m.content:
                        last_brief = content_text(m)
    except Exception as exc:  # noqa: BLE001 - degrade, don't crash the pipeline
        _note(errors, f"research agent stopped early: {type(exc).__name__}: {str(exc)[:200]}")
        _say(f"  !! research agent error: {exc}")

    brief = (last_brief or "").strip()
    if not brief and tool_notes:
        # Agent was cut off before writing the final brief: distill the
        # collected tool results into a proper structured brief (one extra
        # LLM call, no tools). Falls back to the raw material if that fails.
        material = "\n\n".join(tool_notes[-8:])
        _say("distilling partial research material into a structured brief")
        distilled = ""
        try:
            llm2 = get_llm(settings)
            resp = llm2.invoke(
                [
                    SystemMessage(prompts.DISTILL_SYSTEM),
                    HumanMessage(
                        f"Topic: {topic}\n\n"
                        "Raw material collected by the research agent so far:\n"
                        "---\n"
                        f"{material}\n"
                        "---\n\nWrite the final research brief now."
                    ),
                ]
            )
            distilled = content_text(resp).strip()
        except Exception:  # noqa: BLE001
            pass
        if distilled:
            brief = distilled
            _note(errors, "research brief was cut off; distilled from partial tool results")
        else:
            brief = (
                "## Research material (agent stopped before writing the final brief)\n\n"
                f"{material}\n\n"
                "Reconstruct the key facts, current state, and notable data from the "
                "material above; treat it as unverified raw input and flag gaps."
            )
            _note(errors, "research brief was cut off; assembled raw from partial tool results")
    if not brief:
        brief = (
            "No usable research brief was produced (tooling or model issue). "
            "The report must rely on the model's internal knowledge."
        )
        _note(errors, "research brief missing; falling back to internal knowledge")

    sources = registry.items()
    _say(f"brief: {len(brief)} chars, {len(sources)} sources, {time.time() - started:.0f}s")
    return {"research_brief": brief, "sources": sources, "errors": errors}


# ---------------------------------------------------------------------------
# 2) Outline planning
# ---------------------------------------------------------------------------


def fallback_outline(topic: str, n: int) -> dict:
    """Deterministic outline used when LLM outline generation fails."""
    pool = [
        {
            "objective": "Explain what the topic is and why it matters now.",
            "key_points": [
                "A clear, concise definition",
                "Historical context and how things got to the current state",
                "Who the key stakeholders are",
                "What problem or opportunity it addresses",
            ],
        },
        {
            "objective": "Build the reader's mental model of the underlying mechanics.",
            "key_points": [
                "The fundamental principles involved",
                "Key components and how they interact",
                "A concrete example that makes it tangible",
            ],
        },
        {
            "objective": "Describe the state of the art and where things stand today.",
            "key_points": [
                "The latest important developments",
                "Notable players, products, or initiatives",
                "What has changed in the last two to three years",
            ],
        },
        {
            "objective": "Show where and why it is being used, and the effects.",
            "key_points": [
                "Primary domains of use",
                "Measurable benefits and outcomes",
                "Notable case studies or examples",
            ],
        },
        {
            "objective": "Present the honest downsides and open problems.",
            "key_points": [
                "Technical or practical constraints",
                "Economic, safety, or ethical risks",
                "Common criticisms and how strong they are",
            ],
        },
        {
            "objective": "Summarize and point to where things are heading.",
            "key_points": [
                "Likely trends over the next few years",
                "What would signal success or failure",
                "A concise wrap-up of the key takeaways",
            ],
        },
    ]
    headings = [
        "Introduction and Background",
        "Core Concepts and How It Works",
        "Current State and Key Developments",
        "Applications, Use Cases, and Impact",
        "Challenges, Risks, and Limitations",
        "Future Outlook and Conclusion",
    ]
    n = max(3, min(n, len(pool)))
    # Always keep the introduction (0) and the outlook (last); fill the
    # middle from pool[1:-1] until we reach n sections.
    mid_count = max(0, n - 2)
    selected = sorted({0, len(pool) - 1} | set(range(1, 1 + mid_count)))
    sections = [
        {
            "heading": f"{i + 1}. {headings[s]}",
            "objective": pool[s]["objective"],
            "key_points": pool[s]["key_points"],
        }
        for i, s in enumerate(selected)
    ]
    return {"report_title": f"{topic}: A Research Report", "sections": sections}


def normalize_outline(raw: Any, topic: str, settings: Settings) -> dict | None:
    """Validate/normalize a parsed outline; None when unusable."""
    if not isinstance(raw, dict):
        return None
    sections = raw.get("sections")
    if not isinstance(sections, list) or not sections:
        return None

    cleaned: list[dict] = []
    for s in sections:
        if not isinstance(s, dict):
            continue
        heading = str(s.get("heading") or "").strip()
        if not heading:
            continue
        key_points = [str(p).strip() for p in (s.get("key_points") or []) if str(p).strip()]
        cleaned.append(
            {
                "heading": heading,
                "objective": str(s.get("objective") or "Develop this section thoroughly.").strip(),
                "key_points": key_points,
            }
        )
    if not cleaned:
        return None

    if len(cleaned) > settings.max_sections:
        cleaned = cleaned[: settings.max_sections]
    while len(cleaned) < settings.min_sections:
        idx = len(cleaned) + 1
        cleaned.append(
            {
                "heading": f"{idx}. Additional Considerations",
                "objective": "Cover any remaining important aspects of the topic.",
                "key_points": ["Notable nuances, edge cases, or secondary implications"],
            }
        )

    title = str(raw.get("report_title") or "").strip() or f"{topic}: A Research Report"
    return {"report_title": title[:160], "sections": cleaned}


def plan_outline_node(state: ReportState, settings: Settings) -> dict:
    topic = state.get("topic", "")
    brief = (state.get("research_brief") or "")[: settings.brief_char_budget]
    errors: list[str] = []
    _say(f"planning outline (target: {settings.target_sections} sections)")

    outline: dict | None = None
    prompt = prompts.outline_prompt(
        topic,
        brief,
        settings.target_sections,
        settings.min_sections,
        settings.max_sections,
    )
    for attempt in (1, 2):
        try:
            llm = get_llm(settings, max_tokens=settings.outline_max_tokens)
            resp = llm.invoke([SystemMessage(prompts.OUTLINE_SYSTEM), HumanMessage(prompt)])
            raw_text = content_text(resp)
            parsed = extract_json(raw_text)
            outline = normalize_outline(parsed, topic, settings)
            if outline is not None:
                break
            _note(
                errors,
                f"outline JSON could not be parsed on attempt {attempt} "
                f"(raw head: {raw_text[:120]!r})",
            )
        except Exception as exc:  # noqa: BLE001
            _note(errors, f"outline generation failed on attempt {attempt}: {type(exc).__name__}: {str(exc)[:200]}")

    if outline is None:
        _note(errors, "using deterministic fallback outline")
        outline = fallback_outline(topic, settings.target_sections)

    _say(f"outline: {outline['report_title']!r} ({len(outline['sections'])} sections)")
    return {"outline": outline, "sections": [], "errors": errors}


# ---------------------------------------------------------------------------
# 3) Section writing (parallel Send fan-out; one task per outline section)
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^```[a-zA-Z0-9]*\s*\n(.*)\n?```\s*$", re.DOTALL)


def _strip_code_fences(text: str) -> str:
    m = _FENCE_RE.match(text.strip())
    return m.group(1) if m else text


def fallback_section_body(spec: dict) -> str:
    points = [str(p) for p in (spec.get("key_points") or [])]
    lines = [
        "This section covers the planned objective below. The drafting model was "
        "unavailable or returned an unusable draft, so this scaffold from the "
        "outline should be reviewed or regenerated.",
        "",
        "**Planned key points:**",
        "",
    ]
    lines += [f"- {p}" for p in points] or ["- (none recorded)"]
    return "\n".join(lines)


def write_section_node(
    state: ReportState,
    settings: Settings,
    semaphore: threading.Semaphore | None = None,
) -> dict:
    """Write ONE section, invoked once per outline section via `Send` fan-out.

    `state` here is the per-task Send payload built by
    `graph.route_after_outline`: `topic`, `report_title`, `idx`, `total`,
    `spec`, `other_headings`, `brief`, `word_min`, `word_max`. The result is
    merged into the shared `sections` channel by the `operator.add` reducer;
    outline order is restored later via `report.order_sections` (the `index`
    field), because fan-out completion order is nondeterministic.
    """
    topic = state.get("topic", "")
    idx = int(state.get("idx", 0))
    spec = state.get("spec") or {}
    heading = str(spec.get("heading") or f"Section {idx + 1}").strip()
    errors: list[str] = []

    _say(f"writing section {idx + 1}: {heading}")
    brief = state.get("brief") or ""
    other_headings = state.get("other_headings") or []
    word_min = int(state.get("word_min", settings.section_words[0]))
    word_max = int(state.get("word_max", settings.section_words[1]))
    total = int(state.get("total", idx + 1))

    body = ""
    if semaphore is not None:
        semaphore.acquire()
    try:
        llm = get_llm(settings, max_tokens=settings.section_max_tokens)
        resp = llm.invoke(
            [
                SystemMessage(prompts.SECTION_SYSTEM),
                HumanMessage(
                    prompts.section_prompt(
                        topic,
                        state.get("report_title", topic),
                        idx,
                        total,
                        spec,
                        other_headings,
                        brief,
                        word_min,
                        word_max,
                    )
                ),
            ]
        )
        body = _strip_code_fences(content_text(resp)).strip()
    except Exception as exc:  # noqa: BLE001
        _note(errors, f"section {idx + 1} writing failed: {type(exc).__name__}: {str(exc)[:160]}")
    finally:
        if semaphore is not None:
            semaphore.release()

    if len(body) < 120:
        body = fallback_section_body(spec)
        _note(errors, f"section {idx + 1} fell back to template body")

    _say(f"  section {idx + 1}: {len(body)} chars written")
    return {
        "sections": [{"heading": heading, "body": body, "index": idx}],
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# 4) Executive summary
# ---------------------------------------------------------------------------


def synthesize_summary_node(state: ReportState, settings: Settings) -> dict:
    topic = state.get("topic", "")
    outline = state.get("outline") or {}
    sections = order_sections(state.get("sections") or [])
    errors: list[str] = []
    _say("synthesizing executive summary")

    digest = "\n\n".join(
        f"{s.get('heading', '')}\n{(s.get('body') or '')[:600]}" for s in sections
    )[:8000]

    summary = ""
    try:
        llm = get_llm(settings, max_tokens=900)
        resp = llm.invoke(
            [
                SystemMessage(prompts.SUMMARY_SYSTEM),
                HumanMessage(
                    prompts.summary_prompt(topic, outline.get("report_title", topic), digest)
                ),
            ]
        )
        summary = content_text(resp).strip()
    except Exception as exc:  # noqa: BLE001
        _note(errors, f"summary generation failed: {type(exc).__name__}: {str(exc)[:160]}")

    if not summary and sections:
        summary = (sections[0].get("body") or "")[:300]
        _note(errors, "executive summary fell back to deterministic excerpt")

    return {"summary": summary, "errors": errors}


# ---------------------------------------------------------------------------
# 5) Compile (deterministic)
# ---------------------------------------------------------------------------


def compile_report_node(state: ReportState, settings: Settings) -> dict:
    _say("compiling final report")
    md = render_markdown(state, settings)
    paths = write_report_files(md, state, settings)
    for p in paths:
        _say(f"  wrote {p}")
    return {"report_markdown": md, "output_paths": paths}


# ---------------------------------------------------------------------------
# 6) Persist to database (best effort, non-fatal)
# ---------------------------------------------------------------------------


def _split_output_paths(paths: list[str]) -> tuple[str, str]:
    md_path = next((p for p in paths if str(p).endswith(".md")), "")
    html_path = next((p for p in paths if str(p).endswith(".html")), "")
    return md_path, html_path


def persist_report_node(state: ReportState, settings: Settings) -> dict:
    """Store the finished report in the SQLite database.

    Never fails the pipeline: on any error the issue is recorded in
    `state["errors"]` (which already went into the report footer) and the
    run still succeeds — the files on disk are the source of truth.
    """
    if not settings.db_path:
        _say("persistence disabled (REPORT_DB_PATH is empty)")
        return {}

    errors: list[str] = []
    sections = order_sections(state.get("sections") or [])
    md = state.get("report_markdown") or ""
    md_path, html_path = _split_output_paths(state.get("output_paths") or [])

    html = ""
    if html_path:
        p = Path(html_path)
        if p.is_file():
            try:
                html = p.read_text(encoding="utf-8")
            except OSError:
                html = ""

    record = {
        "topic": state.get("topic", ""),
        "title": report_title(state, settings),
        "markdown": md,
        "html": html,
        "outline": json.dumps(state.get("outline") or {}, ensure_ascii=False),
        "sections": json.dumps(sections, ensure_ascii=False),
        "sources": json.dumps(state.get("sources") or [], ensure_ascii=False),
        "errors": json.dumps(state.get("errors") or [], ensure_ascii=False),
        "section_count": len(sections),
        "source_count": len(state.get("sources") or []),
        "word_count": len(md.split()),
        "status": "completed",
        "md_path": md_path,
        "html_path": html_path,
        "filename_md": Path(md_path).name if md_path else "",
        "filename_html": Path(html_path).name if html_path else "",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    try:
        store = ReportStore(settings.db_path)
        try:
            report_id = store.save_report(record)
        finally:
            store.close()
        _say(f"persisted report id={report_id} ({settings.db_path})")
        return {"report_id": report_id}
    except Exception as exc:  # noqa: BLE001 - persistence must not fail the run
        _note(errors, f"report persistence failed: {type(exc).__name__}: {str(exc)[:160]}")
        return {"errors": errors}
