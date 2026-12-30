"""Research and outline planning concern for the report generation graph."""

from __future__ import annotations

import time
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
from .llm import content_text, get_llm_with_fallback
from .outline import fallback_outline, normalize_outline
from .state import ReportState
from .stage_utils import (
    _note,
    _run_budget_status,
    _say,
    brief_excerpt,
    invoke_chat,
    make_node_llm,
)
from .tools import make_research_tools
from .usage import add_usage as _add_usage, usage_of as _usage_of, zero_usage


def _budget_research_material(tool_notes: list[str], char_budget: int) -> str:
    """Select evidence across all tool observations within a char budget.

    Unlike a fixed last-N slice, notes are retained in chronological order and
    long observations keep both their opening and closing portions so early
    evidence survives rescue distillation.
    """
    budget = max(100, int(char_budget))
    if not tool_notes:
        return ""
    full = "\n\n".join(tool_notes)
    if len(full) <= budget:
        return full

    notes = list(tool_notes)
    # When even one character per observation plus separators exceeds budget,
    # keep evenly spaced representative observations from the whole timeline.
    if budget < 3 * len(notes) - 2:
        max_notes = max(1, (budget + 2) // 3)
        if len(notes) > max_notes:
            if max_notes == 1:
                notes = [notes[0]]
            else:
                indices = sorted(
                    {
                        round(i * (len(notes) - 1) / (max_notes - 1))
                        for i in range(max_notes)
                    }
                )
                notes = [notes[i] for i in indices]

    separator_cost = 2 * (len(notes) - 1)
    available = max(len(notes), budget - separator_cost)
    per_note = max(1, available // len(notes))
    parts: list[str] = []
    for note in notes:
        if len(note) <= per_note:
            parts.append(note)
        elif per_note >= 4:
            head_len = max(1, int(per_note * 0.6))
            tail_len = max(0, per_note - head_len - 3)
            if tail_len:
                parts.append(note[:head_len] + "..." + note[-tail_len:])
            else:
                parts.append(note[:per_note])
        else:
            parts.append(note[:per_note])
    material = "\n\n".join(parts)
    return material[:budget]


def _distill_research_brief(
    factory: Any,
    settings: Settings,
    topic: str,
    material: str,
    usage: dict,
    budget_stopped: bool = False,
) -> str:
    """Distill partial tool notes into a structured brief when research was cut off."""
    if budget_stopped:
        return ""
    try:
        llm = make_node_llm(
            factory,
            settings,
            node="research",
            max_tokens=settings.research_max_tokens,
        )
        return invoke_chat(
            llm,
            prompts.DISTILL_SYSTEM,
            (
                f"Topic: {topic}\n\n"
                "Raw material collected by the research agent so far:\n"
                "---\n"
                f"{material}\n"
                "---\n\nWrite the final research brief now."
            ),
            usage=usage,
        ).strip()
    except Exception:  # noqa: BLE001
        return ""


def research_node(state: ReportState, settings: Settings) -> dict:
    """Run the ReAct research agent; capture its final brief + registered sources.

    Uses a *per-run* `SourceRegistry` (via `make_research_tools`) so concurrent
    pipeline runs never share or clobber each other's `[S#]` source ids.
    """
    topic = state.get("topic", "")
    errors: list[str] = []
    registry = SourceRegistry()
    usage: dict = zero_usage()
    run_started_at = float(state.get("run_started_at") or time.time())

    llm = make_node_llm(
        get_llm_with_fallback,
        settings,
        max_tokens=settings.research_max_tokens,
        node="research",
    )
    agent = create_agent(
        llm,
        make_research_tools(registry, settings),
        system_prompt=SystemMessage(prompts.RESEARCH_SYSTEM),
    )

    _say(f"ReAct research starting: {topic!r}")
    started = time.time()
    last_brief: str | None = None
    tool_notes: list[str] = []  # (tool, short text) for the partial-brief rescue
    budget_stopped = False
    try:
        for update in agent.stream(
            {"messages": [HumanMessage(prompts.research_task(topic))]},
            config={"recursion_limit": settings.max_research_steps},
            stream_mode="updates",
        ):
            for _node_name, node_update in update.items():
                for m in node_update.get("messages") or []:
                    if isinstance(m, AIMessage):
                        _add_usage(usage, _usage_of(m))
                        if m.tool_calls:
                            for tc in m.tool_calls:
                                _say(
                                    f"  -> tool {tc.get('name', '?')}: "
                                    f"{str(tc.get('args', ''))[:110]}"
                                )
                        elif m.content:
                            # Final assistant message with no tool calls = the brief.
                            brief_text = content_text(m).strip()
                            if brief_text:
                                last_brief = brief_text
                    elif isinstance(m, ToolMessage):
                        note = str(m.content)
                        tool_notes.append(f"[{getattr(m, 'name', 'tool')}]: {note}")
                        _say(f"  <- {getattr(m, 'name', 'tool')}: {note[:90]}")
            if (
                settings.run_token_budget > 0
                and usage.get("total_tokens", 0) >= settings.run_token_budget
            ):
                budget_stopped = True
                _note(
                    errors,
                    f"research stopped: run token budget exceeded "
                    f"({usage.get('total_tokens', 0):,} >= "
                    f"{settings.run_token_budget:,} tokens)",
                )
                break
            if (
                settings.run_deadline_s > 0
                and time.time() - run_started_at >= settings.run_deadline_s
            ):
                budget_stopped = True
                _note(
                    errors,
                    f"research stopped: run deadline exceeded "
                    f"({settings.run_deadline_s}s)",
                )
                break
    except Exception as exc:  # noqa: BLE001 - degrade, don't crash the pipeline
        _note(
            errors,
            f"research agent stopped early: {type(exc).__name__}: {str(exc)[:200]}",
        )
        _say(f"  !! research agent error: {exc}")

    brief = (last_brief or "").strip()
    if not brief and tool_notes:
        # Agent was cut off before writing the final brief: distill the
        # collected tool results into a proper structured brief (one extra
        # LLM call, no tools). Falls back to the raw material if that fails.
        material = _budget_research_material(tool_notes, settings.brief_char_budget)
        _say("distilling partial research material into a structured brief")
        distilled = _distill_research_brief(
            get_llm_with_fallback,
            settings,
            topic,
            material,
            usage,
            budget_stopped=budget_stopped,
        )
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
    _say(
        f"brief: {len(brief)} chars, {len(sources)} sources, "
        f"{time.time() - started:.0f}s"
    )
    return {
        "research_brief": brief,
        "sources": sources,
        "usage": usage,
        "errors": errors,
        "run_started_at": run_started_at,
    }


def plan_outline_node(state: ReportState, settings: Settings) -> dict:
    topic = state.get("topic", "")
    brief = brief_excerpt(state, settings)
    errors: list[str] = []
    _say(f"planning outline (target: {settings.target_sections} sections)")

    outline: dict | None = None
    usage: dict = zero_usage()
    budget_reasons = _run_budget_status(state, settings)[0]
    if budget_reasons:
        _note(
            errors,
            f"outline LLM skipped: {'; '.join(budget_reasons)}; using fallback outline",
        )
        outline = fallback_outline(topic, settings.target_sections)
        _say(
            f"outline: {outline['report_title']!r} "
            f"({len(outline['sections'])} sections)"
        )
        return {"outline": outline, "sections": [], "usage": usage, "errors": errors}
    prompt_base = prompts.outline_prompt(
        topic,
        brief,
        settings.target_sections,
        settings.min_sections,
        settings.max_sections,
    )
    last_error = ""
    for attempt in (1, 2):
        prompt = prompt_base
        if last_error:
            prompt += (
                "\n\nYour previous response could not be validated: "
                f"{last_error}\nReturn ONLY valid JSON matching the required shape."
            )
        try:
            llm = make_node_llm(
                get_llm_with_fallback,
                settings,
                max_tokens=settings.outline_max_tokens,
                node="plan_outline",
            )
            raw_text = invoke_chat(
                llm, prompts.OUTLINE_SYSTEM, prompt, usage=usage
            )
            parsed = extract_json(raw_text)
            outline = normalize_outline(parsed, topic, settings)
            if outline is not None:
                break
            last_error = (
                "JSON parse failed or outline schema validation failed "
                "(need report_title plus non-empty sections with valid heading/objective/key_points)."
            )
            _note(
                errors,
                f"outline JSON could not be parsed on attempt {attempt} "
                f"(raw head: {raw_text[:120]!r})",
            )
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            _note(errors, f"outline generation failed on attempt {attempt}: {last_error}")

    if outline is None:
        _note(errors, "using deterministic fallback outline")
        outline = fallback_outline(topic, settings.target_sections)

    _say(
        f"outline: {outline['report_title']!r} "
        f"({len(outline['sections'])} sections)"
    )
    return {"outline": outline, "sections": [], "usage": usage, "errors": errors}
