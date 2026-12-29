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
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

from langchain.agents import create_agent
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from . import prompts
from .citations import (
    SourceRegistry,
    canonicalize_url,
    content_tokens,
    select_evidence_quotes,
    split_prose_sentences,
    validate_citations,
    verify_claims,
)
from .config import Settings
from .json_utils import extract_json
from .llm import content_text, get_llm_with_fallback
from .persistence import ReportStore
from .report import order_sections, render_markdown, report_title, write_report_files
from .rubric import (
    compute_rubric,
    heading_metrics,
    section_word_compliance,
    source_metrics,
)
from .state import ReportState
from .tools import make_research_tools
from .tools.research import _web_fetch as fetch_web_page, _web_search as search_web_query
from .verification import verify_claims_semantically


def _say(msg: str) -> None:
    print(f"    {msg}", flush=True)


def _note(errors: list, msg: str) -> None:
    """Append an error to state and surface it on the console immediately."""
    errors.append(msg)
    _say(f"note: {msg}")


def _usage_of(message: Any) -> dict:
    """Extract token-usage metadata from an LLM response message."""
    meta = getattr(message, "usage_metadata", None) or {}
    return {
        "prompt_tokens": int(meta.get("input_tokens") or 0),
        "completion_tokens": int(meta.get("output_tokens") or 0),
        "total_tokens": int(meta.get("total_tokens") or 0),
    }


def _add_usage(acc: dict, usage: dict) -> dict:
    """Add a usage dict into an accumulator, returning the accumulator."""
    acc["prompt_tokens"] = acc.get("prompt_tokens", 0) + usage.get("prompt_tokens", 0)
    acc["completion_tokens"] = acc.get("completion_tokens", 0) + usage.get("completion_tokens", 0)
    acc["total_tokens"] = acc.get("total_tokens", 0) + usage.get("total_tokens", 0)
    return acc


def _run_budget_status(
    state: ReportState, settings: Settings
) -> tuple[list[str], int, float]:
    """Return (exceeded_reasons, total_tokens, elapsed_s) for run guards."""
    reasons: list[str] = []
    usage = state.get("usage") or {}
    total_tokens = int(usage.get("total_tokens") or 0)
    if settings.run_token_budget > 0 and total_tokens >= settings.run_token_budget:
        reasons.append(
            f"run token budget exceeded ({total_tokens:,} >= "
            f"{settings.run_token_budget:,} tokens)"
        )
    elapsed = 0.0
    started = float(state.get("run_started_at") or 0.0)
    if started > 0:
        elapsed = max(0.0, time.time() - started)
        if settings.run_deadline_s > 0 and elapsed >= settings.run_deadline_s:
            reasons.append(
                f"run deadline exceeded ({elapsed:.0f}s >= {settings.run_deadline_s}s)"
            )
    return reasons, total_tokens, elapsed


def _claims_audit_with_semantics(
    sections: list,
    sources: list,
    settings: Settings,
    *,
    summary: str = "",
    semantic_skip_reason: str = "",
) -> tuple[dict, dict, list[str]]:
    """Run the deterministic claim audit and optional LLM entailment pass.

    Returns ``(audit, semantic_usage, semantic_errors)``. The executive summary
    is audited as an additional pseudo-section so its claims, citations and
    evidence coverage participate in the same grounding gates. Semantic
    verification degrades gracefully to the deterministic audit on LLM
    failure/invalid JSON or when the run budget/deadline guard skips optional
    LLM calls.
    """
    audited_sections = list(sections or [])
    summary_text = str(summary or "").strip()
    if summary_text:
        audited_sections.append(
            {"heading": "Executive Summary", "body": summary_text}
        )
    audit = verify_claims(
        audited_sections,
        sources,
        min_coverage=settings.citation_min_coverage,
        require_source_evidence=settings.require_source_evidence,
        min_overlap=settings.evidence_min_overlap,
        min_evidence_coverage=settings.evidence_min_coverage,
    )
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    errors: list[str] = []
    if settings.claim_audit_enabled and settings.semantic_verification_enabled:
        if semantic_skip_reason:
            audit["semantic_verification"] = {
                "enabled": True,
                "status": "budget-skipped",
                "checked": 0,
                "supported": 0,
                "rejected": 0,
                "invalid": 0,
                "exact_quotes": 0,
                "reason": semantic_skip_reason,
            }
        else:
            result = verify_claims_semantically(
                audited_sections, sources, audit, settings
            )
            audit = result["audit"]
            usage = result["usage"]
            errors = list(result["errors"])
    else:
        audit["semantic_verification"] = {
            "enabled": False,
            "status": "disabled",
            "checked": 0,
            "supported": 0,
            "rejected": 0,
            "invalid": 0,
            "exact_quotes": 0,
        }
    return audit, usage, errors


def _critic_maybe_retry(
    llm: Any,
    base_prompt: str,
    spec: dict,
    body: str,
    word_min: int,
    word_max: int,
    settings: Settings,
    errors: list,
    usage: dict | None = None,
    sources: list | None = None,
) -> str:
    """Run the critic on a draft section; retry once if the score is low.

    Returns the (possibly improved) body string. Token usage for critic and
    retry LLM calls is added to ``usage`` when provided.
    """
    critic_llm = get_llm_with_fallback(
        settings,
        temperature=0.0,
        max_tokens=settings.critic_max_tokens,
        node="critic",
    )
    critique_resp = critic_llm.invoke(
        [
            SystemMessage(prompts.CRITIC_SYSTEM),
            HumanMessage(prompts.critic_prompt(spec, body, word_min, word_max)),
        ]
    )
    if usage is not None:
        _add_usage(usage, _usage_of(critique_resp))
    critique = extract_json(content_text(critique_resp))
    if not isinstance(critique, dict):
        return body
    try:
        score = float(critique.get("score", 10))
    except (TypeError, ValueError):
        return body
    if score >= settings.critic_min_score:
        return body

    # Low score — retry with the critique attached
    issues = critique.get("issues") or []
    issues_txt = "\n".join(f"- {i}" for i in issues) or "(no specific issues listed)"
    retry_prompt = base_prompt + (
        "\n\nA reviewer flagged the following issues with a first draft — "
        "revise and fix them, keeping the same section heading and staying "
        "within the word budget:\n"
        + issues_txt
        + "\n\n"
        + str(critique.get("suggestions") or "").strip()
    )
    _note(errors, f"section critic retried (score {score:.2f})")
    heading = str(spec.get("heading") or "").strip()
    try:
        retry_resp = llm.invoke(
            [
                SystemMessage(prompts.SECTION_SYSTEM),
                HumanMessage(retry_prompt),
            ]
        )
        if usage is not None:
            _add_usage(usage, _usage_of(retry_resp))
        retry_body = _clean_section_body(content_text(retry_resp), heading)
        if len(retry_body) >= 120:
            words = len(retry_body.split())
            min_words = max(1, int(word_min * 0.8))
            max_words = max(min_words, int(word_max * 1.2))
            if not (min_words <= words <= max_words):
                _note(
                    errors,
                    f"section critic retry rejected: {words} words outside "
                    f"{min_words}-{max_words} budget",
                )
                return body
            if sources is not None:
                cit_issues = [
                    issue
                    for issue in validate_citations(
                        [{"heading": heading, "body": retry_body}], sources
                    )
                    if issue.startswith("error:")
                ]
                if cit_issues:
                    _note(errors, f"section critic retry rejected: {cit_issues[0]}")
                    return body
            return retry_body
    except Exception:  # noqa: BLE001
        pass
    return body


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
    usage: dict = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    run_started_at = float(state.get("run_started_at") or time.time())

    llm = get_llm_with_fallback(
        settings, max_tokens=settings.research_max_tokens, node="research"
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
                                _say(f"  -> tool {tc.get('name', '?')}: {str(tc.get('args', ''))[:110]}")
                        elif m.content:
                            # Final assistant message with no tool calls = the brief.
                            brief_text = content_text(m).strip()
                            if brief_text:
                                last_brief = brief_text
                    elif isinstance(m, ToolMessage):
                        note = str(m.content)[:800]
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
        if not budget_stopped:
            try:
                llm2 = get_llm_with_fallback(
                    settings, max_tokens=settings.research_max_tokens, node="research"
                )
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
                _add_usage(usage, _usage_of(resp))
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
    return {
        "research_brief": brief,
        "sources": sources,
        "usage": usage,
        "errors": errors,
        "run_started_at": run_started_at,
    }


# ---------------------------------------------------------------------------
# 2) Outline planning
# ---------------------------------------------------------------------------


def _strip_heading_number(heading: str) -> str:
    return re.sub(r"^\s*\d+[.)]\s*", "", (heading or "").strip()).strip()


def _default_section_queries(topic: str, heading: str, objective: str = "") -> list[str]:
    """Deterministic fallback retrieval queries for a section."""
    topic = (topic or "").strip() or "report topic"
    clean_heading = _strip_heading_number(heading) or topic
    queries = [f"{topic} {clean_heading}".strip()]
    objective = (objective or "").strip()
    if objective:
        queries.append(f"{topic} {objective[:120]}".strip())
    queries.append(f"{topic} {clean_heading} data evidence latest developments".strip())
    return queries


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
    n = max(3, min(int(n), 12))
    while len(pool) < n:
        extra = len(pool) + 1
        pool.append(
            {
                "objective": "Cover any additional important considerations.",
                "key_points": [
                    "Notable nuances and edge cases",
                    "Secondary implications and open questions",
                ],
            }
        )
        headings.append(f"Additional Considerations {extra - 5}")
    # Always keep the introduction (0) and the outlook (last); fill the
    # middle from pool[1:-1] until we reach n sections.
    mid_count = max(0, n - 2)
    selected = sorted({0, len(pool) - 1} | set(range(1, 1 + mid_count)))
    sections = [
        {
            "heading": f"{i + 1}. {headings[s]}",
            "objective": pool[s]["objective"],
            "key_points": pool[s]["key_points"],
            "queries": _default_section_queries(topic, headings[s], pool[s]["objective"]),
        }
        for i, s in enumerate(selected)
    ]
    return {"report_title": f"{topic}: A Research Report", "sections": sections}


class OutlineSectionSpec(BaseModel):
    """Validated outline section specification (coerces loose LLM output)."""

    model_config = ConfigDict(extra="ignore")

    heading: str = Field(..., min_length=1, max_length=200)
    objective: str = Field(default="Develop this section thoroughly.", min_length=1, max_length=1000)
    key_points: list[str] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)

    @field_validator("heading", mode="before")
    @classmethod
    def _coerce_heading(cls, value: Any) -> str:
        return str(value).strip()[:200] if value is not None else ""

    @field_validator("objective", mode="before")
    @classmethod
    def _coerce_objective(cls, value: Any) -> str:
        text = str(value).strip()[:1000] if value is not None else ""
        return text or "Develop this section thoroughly."

    @field_validator("key_points", mode="before")
    @classmethod
    def _coerce_key_points(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, (list, tuple)):
            return [str(point).strip() for point in value if str(point).strip()]
        return []

    @field_validator("queries", mode="before")
    @classmethod
    def _coerce_queries(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            raw = [value]
        elif isinstance(value, (list, tuple)):
            raw = value
        else:
            raw = []
        queries = []
        seen = set()
        for item in raw:
            query = str(item).strip()[:200]
            if query and query.lower() not in seen:
                queries.append(query)
                seen.add(query.lower())
        return queries[:4]


class OutlineSpec(BaseModel):
    """Validated outline wrapper."""

    model_config = ConfigDict(extra="ignore")

    report_title: str = ""
    sections: list[OutlineSectionSpec] = Field(default_factory=list)

    @field_validator("report_title", mode="before")
    @classmethod
    def _coerce_title(cls, value: Any) -> str:
        return str(value).strip()[:200] if value is not None else ""


def normalize_outline(raw: Any, topic: str, settings: Settings) -> dict | None:
    """Validate/normalize a parsed outline via Pydantic; None when unusable."""
    if not isinstance(raw, dict):
        return None
    sections_raw = raw.get("sections")
    if not isinstance(sections_raw, list) or not sections_raw:
        return None

    cleaned: list[dict] = []
    for item in sections_raw:
        if not isinstance(item, dict):
            continue
        try:
            section = OutlineSectionSpec.model_validate(item)
        except ValidationError:
            continue
        cleaned.append(section.model_dump())
    if not cleaned:
        return None

    if len(cleaned) > settings.max_sections:
        cleaned = cleaned[: settings.max_sections]
    while len(cleaned) < settings.min_sections:
        idx = len(cleaned) + 1
        heading = f"{idx}. Additional Considerations"
        cleaned.append(
            {
                "heading": heading,
                "objective": "Cover any remaining important aspects of the topic.",
                "key_points": ["Notable nuances, edge cases, or secondary implications"],
                "queries": _default_section_queries(topic, heading),
            }
        )

    title = OutlineSpec.model_validate(
        {"report_title": raw.get("report_title") or ""}
    ).report_title.strip()
    if not title:
        title = f"{topic}: A Research Report"
    return {"report_title": title[:160], "sections": cleaned}


def plan_outline_node(state: ReportState, settings: Settings) -> dict:
    topic = state.get("topic", "")
    brief = (state.get("research_brief") or "")[: settings.brief_char_budget]
    errors: list[str] = []
    _say(f"planning outline (target: {settings.target_sections} sections)")

    outline: dict | None = None
    usage: dict = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    budget_reasons = _run_budget_status(state, settings)[0]
    if budget_reasons:
        _note(errors, f"outline LLM skipped: {'; '.join(budget_reasons)}; using fallback outline")
        outline = fallback_outline(topic, settings.target_sections)
        _say(f"outline: {outline['report_title']!r} ({len(outline['sections'])} sections)")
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
            llm = get_llm_with_fallback(
                settings,
                max_tokens=settings.outline_max_tokens,
                node="plan_outline",
            )
            resp = llm.invoke([SystemMessage(prompts.OUTLINE_SYSTEM), HumanMessage(prompt)])
            _add_usage(usage, _usage_of(resp))
            raw_text = content_text(resp)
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

    _say(f"outline: {outline['report_title']!r} ({len(outline['sections'])} sections)")
    return {"outline": outline, "sections": [], "usage": usage, "errors": errors}


# ---------------------------------------------------------------------------
# 2.5) Per-section retrieval packets (query decomposition + evidence packets)
# ---------------------------------------------------------------------------


def _section_query_list(topic: str, spec: dict, settings: Settings) -> list[str]:
    raw = spec.get("queries") or []
    if isinstance(raw, str):
        raw = [raw]
    queries = [str(q).strip()[:200] for q in raw if str(q).strip()]
    fallback = _default_section_queries(
        topic, spec.get("heading") or "", spec.get("objective") or ""
    )
    seen = {q.lower() for q in queries}
    for candidate in fallback:
        if len(queries) >= max(1, settings.section_retrieval_queries):
            break
        if candidate.lower() not in seen:
            queries.append(candidate)
            seen.add(candidate.lower())
    if not queries:
        queries = fallback
    return queries[: max(1, settings.section_retrieval_queries)]


def _section_keywords(spec: dict) -> str:
    heading = _strip_heading_number(str(spec.get("heading") or ""))
    objective = str(spec.get("objective") or "").strip()
    points = [str(p).strip() for p in (spec.get("key_points") or []) if str(p).strip()]
    return " ".join(part for part in (heading, objective, " ".join(points)) if part)


_AUTHORITATIVE_DOMAINS = {
    "arxiv.org", "nature.com", "science.org", "ieee.org", "acm.org",
    "pubmed.ncbi.nlm.nih.gov", "nih.gov", "who.int", "nasa.gov",
    "energy.gov", "iea.org", "weforum.org", "mit.edu", "stanford.edu",
    "deloitte.com", "mckinsey.com", "bcg.com", "statista.com",
    "reuters.com", "apnews.com", "bbc.com",
}


def _source_host(src: dict) -> str:
    url = str(src.get("url") or "").strip()
    if not url:
        return ""
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def source_authority_score(src: dict) -> float:
    """Heuristic authority/reliability score in [0.2, 1.0] from source domain."""
    host = _source_host(src)
    if not host:
        return 0.3
    root = host.split(".", 1)[-1] if host.count(".") > 1 else host
    if host.endswith((".gov", ".edu")) or root in ("gov", "edu"):
        return 0.95
    if host in _AUTHORITATIVE_DOMAINS or any(
        host.endswith("." + domain) or host == domain
        for domain in _AUTHORITATIVE_DOMAINS
    ):
        return 0.9
    if host.endswith(".org"):
        return 0.7
    if host.endswith(".arxiv.org") or host.startswith("arxiv."):
        return 0.9
    if host.endswith((".blog", ".medium.com", ".substack.com", ".wordpress.com")):
        return 0.4
    return 0.55


def source_freshness_score(src: dict) -> float:
    """Heuristic freshness score from publication years in source metadata."""
    text = " ".join(
        [
            str(src.get("title") or ""),
            str(src.get("url") or ""),
            str(src.get("snippet") or ""),
            str(src.get("evidence") or "")[:4000],
        ]
    )
    years = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", text)]
    if not years:
        return 0.5
    latest = max(years)
    current_year = datetime.now().year
    gap = current_year - latest
    if gap <= 1:
        return 1.0
    if gap == 2:
        return 0.8
    if gap == 3:
        return 0.65
    if gap == 4:
        return 0.45
    return 0.25


def _source_content_key(src: dict) -> str:
    """Normalized content fingerprint used to deduplicate mirrored sources."""
    evidence = re.sub(r"\s+", " ", str(src.get("evidence") or "").strip()).lower()
    if evidence:
        return "evidence:" + evidence[:900]
    snippet = re.sub(r"\s+", " ", str(src.get("snippet") or "").strip()).lower()
    if snippet:
        return "snippet:" + snippet[:400]
    title = re.sub(r"\s+", " ", str(src.get("title") or "").strip()).lower()
    url = canonicalize_url(str(src.get("url") or ""))
    return "title:" + (title[:160] or url)


def _rank_sources_for_section(spec: dict, sources: list, limit: int) -> list[tuple[float, dict]]:
    keywords = _section_keywords(spec)
    keyword_set = set(content_tokens(keywords))
    if not keyword_set:
        return []
    raw_ranked: list[tuple[float, int, dict]] = []
    for src in sources or []:
        if not isinstance(src, dict) or not src.get("url"):
            continue
        text = " ".join(
            [
                str(src.get("title") or ""),
                str(src.get("snippet") or ""),
                str(src.get("evidence") or "")[:12000],
            ]
        )
        source_tokens = set(content_tokens(text))
        overlap = len(keyword_set & source_tokens) / len(keyword_set)
        if overlap <= 0:
            continue
        read_state = str(src.get("read_state") or "discovered")
        bonus = 0.45 if read_state == "retrieved" else 0.25 if read_state == "partial" else 0.0
        authority = source_authority_score(src)
        freshness = source_freshness_score(src)
        score = overlap + bonus + 0.20 * authority + 0.15 * freshness
        raw_ranked.append((score, int(src.get("id") or 0), src))
    raw_ranked.sort(key=lambda item: (-item[0], item[1]))

    # Drop content-duplicate sources (mirrors/reprints) while preserving the
    # highest-ranked representative, then slightly penalize repeated domains
    # to encourage source independence.
    deduped: list[tuple[float, int, dict]] = []
    seen_content: set[str] = set()
    domain_counts: dict[str, int] = {}
    for score, source_id, src in raw_ranked:
        key = _source_content_key(src)
        if key in seen_content:
            continue
        seen_content.add(key)
        host = _source_host(src)
        repeat = domain_counts.get(host, 0)
        domain_counts[host] = repeat + 1
        adjusted = score - min(0.15, 0.05 * repeat)
        deduped.append((adjusted, source_id, src))
    deduped.sort(key=lambda item: (-item[0], item[1]))
    return [(score, src) for score, _, src in deduped[: max(1, int(limit))]]


def build_section_packets(
    outline_sections: list,
    brief: str,
    sources: list,
    *,
    budget: int,
    source_limit: int = 8,
    quotes_per_source: int = 3,
) -> dict:
    """Build a budgeted evidence packet for each outline section.

    Packets select section-relevant sources, attach up to
    ``quotes_per_source`` verbatim evidence passages (or snippets when only
    discovered), and include relevant brief extracts. Every packet references
    the global [S#] ids so writers can cite while drafting; packet content
    itself is deterministic and testable.
    """
    sections = list(outline_sections or [])
    budget = max(300, int(budget or 9000))
    quotes_per_source = max(1, int(quotes_per_source or 3))
    brief_lines = [
        re.sub(r"\s+", " ", line.strip())
        for line in (brief or "").splitlines()
        if line.strip()
    ]
    packets: dict[str, str] = {}
    for idx, spec in enumerate(sections):
        if not isinstance(spec, dict):
            spec = {}
        heading = str(spec.get("heading") or f"Section {idx + 1}")
        objective = str(spec.get("objective") or "Develop this section thoroughly.")
        points = [
            str(p).strip() for p in (spec.get("key_points") or []) if str(p).strip()
        ]
        keywords = _section_keywords(spec)
        keyword_set = set(content_tokens(keywords))
        lines = [
            f"## Section Evidence Packet: {heading}",
            f"Objective: {objective}",
            f"Key points: {'; '.join(points) or '(none)'}",
            "",
        ]
        used_chars = sum(len(line) + 1 for line in lines)

        ranked = _rank_sources_for_section(spec, sources, source_limit)
        evidence_blocks: list[str] = []
        snippet_blocks: list[str] = []
        for score, src in ranked:
            source_id = int(src.get("id") or 0)
            evidence = str(src.get("evidence") or "").strip()
            snippet = str(src.get("snippet") or "").strip()
            state = str(src.get("read_state") or "discovered")
            quotes = (
                select_evidence_quotes(
                    evidence, keywords, limit=quotes_per_source, min_overlap=0.15
                )
                if evidence
                else []
            )
            header = (
                f"[S{source_id}] {str(src.get('title') or src.get('url') or '')} — "
                f"{src.get('url') or ''} ({state})"
            )
            if evidence and quotes:
                entry = [header]
                for quote in quotes[:quotes_per_source]:
                    if len(quote) > 600:
                        quote = quote[:597].rstrip() + "..."
                    entry.append(f'  Quote: "{quote}"')
                evidence_blocks.append("\n".join(entry))
            elif snippet:
                snippet_blocks.append(
                    header + f'\n  Snippet: "{snippet[:300]}"'
                )

        evidence_header = (
            "Evidence-backed sources (cite inline as [S#] ONLY from these Quote entries):"
        )
        snippet_header = (
            "Discovery-only snippets (do NOT cite these ids as evidence; mark claims "
            "from them [unverified]):"
        )
        if evidence_blocks and used_chars + len(evidence_header) + 1 <= budget:
            lines.append(evidence_header)
            used_chars += len(evidence_header) + 1
            for block in evidence_blocks:
                if used_chars + len(block) + 2 > budget:
                    break
                lines.append(block)
                lines.append("")
                used_chars += len(block) + 2
        if snippet_blocks and used_chars + len(snippet_header) + 1 <= budget:
            lines.append(snippet_header)
            used_chars += len(snippet_header) + 1
            for block in snippet_blocks:
                if used_chars + len(block) + 2 > budget:
                    break
                lines.append(block)
                lines.append("")
                used_chars += len(block) + 2
        if not evidence_blocks:
            note = (
                "No retrieved-evidence sources matched this section; mark claims "
                "[unverified] unless backed by packet quotes."
            )
            if used_chars + len(note) + 1 <= budget:
                lines.append(note)
                used_chars += len(note) + 1

        relevant_lines: list[str] = []
        if keyword_set:
            scored = [
                (len(keyword_set & set(content_tokens(line))), pos, line)
                for pos, line in enumerate(brief_lines)
            ]
            scored = [item for item in scored if item[0] > 0]
            scored.sort(key=lambda item: (-item[0], item[1]))
            relevant_lines = [line for _, _, line in scored[:8]]
        else:
            relevant_lines = brief_lines[:8]
        if relevant_lines:
            lines.append(
                "Research brief context (NOT citable evidence; citations stripped; "
                "use only for orientation and do not cite ids from this section):"
            )
            for line in relevant_lines:
                clipped = re.sub(r"\[S\d+\]", "", line).strip()[:400]
                if used_chars + len(clipped) + 3 > budget:
                    break
                lines.append(f"- {clipped}")
                used_chars += len(clipped) + 3

        packet = "\n".join(lines).rstrip()
        if len(packet) > budget:
            packet = packet[:budget].rstrip()
        packets[str(idx)] = packet
    return packets


def retrieve_evidence_node(state: ReportState, settings: Settings) -> dict:
    """Run section-specific retrieval and build per-section evidence packets.

    The broad research brief is enriched with targeted web searches based on
    each outline section's decomposed queries. Up to
    ``section_retrieval_fetch_top`` new sources per section are fetched so their
    verbatim page evidence is attached to the ledger. Retrieval failures are
    recorded in ``state['errors']`` but never fail the pipeline.
    """
    outline = state.get("outline") or {}
    sections = outline.get("sections") or []
    topic = state.get("topic") or ""
    brief = (state.get("research_brief") or "")[: settings.brief_char_budget]
    registry = SourceRegistry.from_items(state.get("sources") or [])
    errors: list[str] = []
    trace_sections: list[dict] = []

    if sections and settings.section_retrieval_enabled:
        existing = registry.items()
        fetched_urls = {
            canonicalize_url(str(src.get("url") or ""))
            for src in existing
            if src.get("evidence")
            and str(src.get("read_state") or "") in ("retrieved", "partial")
        }
        attempted_urls: set[str] = set()
        shared_lock = threading.Lock()

        def process_section(idx: int, spec: object) -> dict:
            spec_dict = spec if isinstance(spec, dict) else {}
            queries = _section_query_list(topic, spec_dict, settings)
            remaining_fetch = max(0, settings.section_retrieval_fetch_top)
            section_trace = {
                "index": idx,
                "heading": str(spec_dict.get("heading") or f"Section {idx + 1}"),
                "queries": queries,
                "searches": 0,
                "fetch_attempts": [],
                "fetched": [],
                "packet_chars": 0,
            }
            for query in queries:
                if not query:
                    continue
                _say(f"  retrieval section {idx + 1}: search {query!r}")
                with shared_lock:
                    before_urls = {
                        canonicalize_url(str(src.get("url") or ""))
                        for src in registry.items()
                    }
                try:
                    result_text = search_web_query(query, settings, registry)
                    section_trace["searches"] += 1
                except Exception as exc:  # noqa: BLE001 - retrieval must not crash
                    _note(
                        errors,
                        f"section {idx + 1} retrieval search failed: "
                        f"{type(exc).__name__}: {str(exc)[:120]}",
                    )
                    continue
                if remaining_fetch <= 0:
                    continue
                urls = re.findall(r"URL:\s*(\S+)", str(result_text or ""))
                candidates: list[str] = []
                if urls:
                    candidates = list(urls)
                else:
                    for src in registry.items():
                        url = str(src.get("url") or "")
                        canon = canonicalize_url(url)
                        if (
                            canon
                            and canon not in before_urls
                            and str(src.get("read_state") or "discovered") == "discovered"
                        ):
                            candidates.append(url)
                selected_urls: list[str] = []
                with shared_lock:
                    for url in candidates[:remaining_fetch]:
                        canon = canonicalize_url(url)
                        if (
                            canon
                            and canon not in fetched_urls
                            and canon not in attempted_urls
                        ):
                            attempted_urls.add(canon)
                            section_trace["fetch_attempts"].append(url)
                            selected_urls.append(url)
                for url in selected_urls:
                    canon = canonicalize_url(url)
                    if not canon or canon in fetched_urls:
                        continue
                    _say(f"  retrieval section {idx + 1}: fetch {url}")
                    try:
                        fetch_web_page(url, settings, registry)
                        fetched_item = next(
                            (
                                src
                                for src in registry.items()
                                if canonicalize_url(str(src.get("url") or "")) == canon
                            ),
                            None,
                        )
                        state_after = str((fetched_item or {}).get("read_state") or "")
                        with shared_lock:
                            fetched_urls.add(canon)
                            if state_after in ("retrieved", "partial"):
                                section_trace["fetched"].append(url)
                            else:
                                _note(
                                    errors,
                                    f"section {idx + 1} retrieval fetch unavailable: {url}",
                                )
                    except Exception as exc:  # noqa: BLE001
                        with shared_lock:
                            _note(
                                errors,
                                f"section {idx + 1} retrieval fetch failed: "
                                f"{type(exc).__name__}: {str(exc)[:120]}",
                            )
                    remaining_fetch -= 1
                    if remaining_fetch <= 0:
                        break
            return section_trace

        workers = max(
            1, min(settings.section_retrieval_max_parallel, len(sections))
        )
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                trace_sections = list(
                    pool.map(
                        lambda pair: process_section(pair[0], pair[1]),
                        enumerate(sections),
                    )
                )
        else:
            trace_sections = [
                process_section(idx, spec) for idx, spec in enumerate(sections)
            ]
        trace_sections.sort(key=lambda t: int(t.get("index") or 0))

    search_count = sum(int(t.get("searches") or 0) for t in trace_sections)
    fetch_attempt_count = sum(
        len(t.get("fetch_attempts") or []) for t in trace_sections
    )
    fetch_count = sum(len(t.get("fetched") or []) for t in trace_sections)
    failed_fetch_count = max(0, fetch_attempt_count - fetch_count)

    sources = registry.items()
    packets = build_section_packets(
        sections,
        brief,
        sources,
        budget=settings.section_packet_char_budget,
        source_limit=settings.section_packet_source_limit,
        quotes_per_source=settings.section_packet_quotes_per_source,
    )
    for trace_section in trace_sections:
        packet = packets.get(str(trace_section["index"])) or ""
        trace_section["packet_chars"] = len(packet)
    retrieval_trace = {
        "enabled": bool(settings.section_retrieval_enabled),
        "config": {
            "queries": settings.section_retrieval_queries,
            "fetch_top": settings.section_retrieval_fetch_top,
            "packet_char_budget": settings.section_packet_char_budget,
            "packet_source_limit": settings.section_packet_source_limit,
            "quotes_per_source": settings.section_packet_quotes_per_source,
            "max_parallel": settings.section_retrieval_max_parallel,
        },
        "search_count": search_count,
        "fetch_count": fetch_count,
        "fetch_attempt_count": fetch_attempt_count,
        "failed_fetch_count": failed_fetch_count,
        "sections": trace_sections,
        "source_counts": {
            "total": len(sources),
            "retrieved": sum(
                1 for src in sources
                if str(src.get("read_state") or "") == "retrieved"
            ),
            "partial": sum(
                1 for src in sources
                if str(src.get("read_state") or "") == "partial"
            ),
            "evidence": sum(1 for src in sources if str(src.get("evidence") or "").strip()),
        },
    }
    _say(
        f"built {len(packets)} section evidence packets ({len(sources)} sources, "
        f"{fetch_count} fetched)"
    )
    return {
        "section_packets": packets,
        "sources": sources,
        "errors": errors,
        "retrieval_trace": retrieval_trace,
    }


# ---------------------------------------------------------------------------
# 3) Section writing (parallel Send fan-out; one task per outline section)
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^```[a-zA-Z0-9]*\s*\n(.*)\n?```\s*$", re.DOTALL)
_HEADING_LINE_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def _strip_code_fences(text: str) -> str:
    m = _FENCE_RE.match(text.strip())
    return m.group(1) if m else text


def _normalize_heading_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _strip_leading_section_heading(body: str, heading: str) -> str:
    """Remove a duplicated leading heading line from a generated section body.

    Models occasionally repeat the section heading (sometimes as an H2/H3
    line) despite instructions not to. Rendering adds its own ``## heading``,
    so strip a matching leading heading deterministically.
    """
    lines = (body or "").strip().splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        return ""
    match = _HEADING_LINE_RE.match(lines[0].strip())
    if match and heading:
        title_norm = _normalize_heading_text(match.group(2))
        heading_norm = _normalize_heading_text(heading)
        if heading_norm and (
            title_norm == heading_norm
            or title_norm.endswith(heading_norm)
            or title_norm.startswith(heading_norm)
            or heading_norm in title_norm
            or title_norm in heading_norm
        ):
            lines = lines[1:]
            while lines and not lines[0].strip():
                lines.pop(0)
            return "\n".join(lines).strip()
    return "\n".join(lines).strip()


def _clean_section_body(text: str, heading: str) -> str:
    """Strip fences and any duplicated leading section heading."""
    cleaned = _strip_code_fences(text).strip()
    return _strip_leading_section_heading(cleaned, heading)


def _select_salient_sentences(body: str, keywords: str, max_chars: int) -> str:
    """Select salient sentences from the *full* body within a char budget.

    Unlike head/tail sampling, this preserves claims across the whole section
    by ranking sentences on keyword overlap, inline citations, and concrete
    numbers. Sentence order is restored after selection.
    """
    body = (body or "").strip()
    max_chars = max(1, int(max_chars or 1))
    if len(body) <= max_chars:
        return body
    sentences = split_prose_sentences(body)
    if not sentences:
        return body[:max_chars]
    keyword_tokens = set(content_tokens(keywords))
    scored: list[tuple[float, int, str]] = []
    for pos, sentence in enumerate(sentences):
        sentence_tokens = set(content_tokens(sentence))
        overlap = (
            len(keyword_tokens & sentence_tokens) / len(keyword_tokens)
            if keyword_tokens
            else 0.0
        )
        citations = len(re.findall(r"\[S\d+\]", sentence))
        numbers = len(re.findall(r"\b\d+(?:[.,]\d+)?\b", sentence))
        score = (
            3.0 * overlap
            + min(citations, 3) * 1.0
            + min(numbers, 3) * 0.5
            + (0.2 if pos == 0 else 0.0)
        )
        scored.append((score, pos, sentence))
    scored.sort(key=lambda item: (-item[0], item[1]))
    selected: list[tuple[int, str]] = []
    used = 0
    for score, pos, sentence in scored:
        sentence = sentence.strip()
        if not sentence:
            continue
        block_len = len(sentence) + (1 if used else 0)
        if used + block_len > max_chars:
            continue
        selected.append((pos, sentence))
        used += block_len
    if not selected:
        shortest = min(sentences, key=len)
        return shortest[:max_chars]
    selected.sort(key=lambda item: item[0])
    return " ".join(sentence for _, sentence in selected)[:max_chars]


def _build_summary_digest(sections: list, outline: Any, budget: int) -> str:
    """Build a structured section digest covering the full report.

    Each section contributes heading/objective/key points plus either the full
    body (when it fits its budget) or salient sentences selected across the
    entire body. No section is reduced to only its opening/closing lines.
    """
    sections = list(sections or [])
    budget = max(400, int(budget or 12000))
    if not sections:
        return ""
    specs_by_idx = {
        i: spec for i, spec in enumerate(outline.get("sections") or []) if isinstance(spec, dict)
    }
    separators = 2 * (len(sections) - 1)
    available = max(len(sections) * 80, budget - separators)
    per_section = max(80, available // len(sections))
    parts: list[str] = []
    for pos, sec in enumerate(sections):
        idx = sec.get("index")
        spec: dict = specs_by_idx.get(idx) or {} if isinstance(idx, int) else {}
        heading = sec.get("heading") or (spec.get("heading") if spec else f"Section {pos + 1}")
        objective = str(spec.get("objective") or "").strip()
        key_points = [
            str(p).strip() for p in (spec.get("key_points") or []) if str(p).strip()
        ]
        header = f"## {heading}"
        if objective:
            header += f"\nObjective: {objective}"
        if key_points:
            header += "\nKey points: " + "; ".join(key_points[:5])
        header_budget = max(60, per_section // 3)
        header = header[:header_budget].rstrip()
        body_budget = max(40, per_section - len(header) - 1)
        keywords = " ".join([heading, objective, " ".join(key_points)])
        body_text = _select_salient_sentences(
            sec.get("body") or "", keywords, body_budget
        )
        parts.append(header + "\n" + body_text)
    digest = "\n\n".join(parts)
    return digest[:budget]


def _deterministic_summary_fallback(
    sections: list, outline: Any, max_chars: int = 900
) -> str:
    """Fallback summary assembled from salient sentences of every section."""
    sections = list(sections or [])
    max_chars = max(120, int(max_chars or 900))
    if not sections:
        return ""
    specs_by_idx = {
        i: spec for i, spec in enumerate(outline.get("sections") or []) if isinstance(spec, dict)
    }
    per_section = max(80, max_chars // len(sections))
    parts: list[str] = []
    for pos, sec in enumerate(sections):
        idx = sec.get("index")
        spec: dict = specs_by_idx.get(idx) or {} if isinstance(idx, int) else {}
        heading = sec.get("heading") or (spec.get("heading") if spec else f"Section {pos + 1}")
        keywords = " ".join(
            [
                heading,
                str(spec.get("objective") or ""),
                " ".join(str(p) for p in (spec.get("key_points") or [])),
            ]
        )
        excerpt = _select_salient_sentences(
            sec.get("body") or "", keywords, per_section
        )
        if excerpt:
            parts.append(excerpt)
    fallback = " ".join(parts).strip()
    return fallback[:max_chars]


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
    usage: dict = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    _say(f"writing section {idx + 1}: {heading}")
    brief = state.get("brief") or ""
    other_headings = state.get("other_headings") or []
    word_min = int(state.get("word_min", settings.section_words[0]))
    word_max = int(state.get("word_max", settings.section_words[1]))
    total = int(state.get("total", idx + 1))

    body = ""
    packet = state.get("packet") or state.get("brief") or ""
    budget_reasons = state.get("budget_reasons") or []
    if budget_reasons:
        _note(
            errors,
            f"section {idx + 1} LLM skipped: {'; '.join(budget_reasons)}; "
            "using template fallback",
        )
    else:
        if semaphore is not None:
            semaphore.acquire()
        try:
            llm = get_llm_with_fallback(
                settings, max_tokens=settings.section_max_tokens, node="write_section"
            )
            base_prompt = prompts.section_prompt(
                topic,
                state.get("report_title", topic),
                idx,
                total,
                spec,
                other_headings,
                brief,
                word_min,
                word_max,
                packet=packet,
            )
            resp = llm.invoke(
                [
                    SystemMessage(prompts.SECTION_SYSTEM),
                    HumanMessage(base_prompt),
                ]
            )
            _add_usage(usage, _usage_of(resp))
            body = _clean_section_body(content_text(resp), heading)

            # Optional critic pass: score the draft and retry once if it's weak.
            if settings.critic_enabled and len(body) >= 120:
                try:
                    critic_body = _critic_maybe_retry(
                        llm,
                        base_prompt,
                        spec,
                        body,
                        word_min,
                        word_max,
                        settings,
                        errors,
                        usage=usage,
                        sources=state.get("sources") or [],
                    )
                    if critic_body != body:
                        body = critic_body
                        _say(f"  section {idx + 1}: critic improved draft")
                except Exception as exc:  # noqa: BLE001
                    _note(errors, f"section {idx + 1} critic failed: {type(exc).__name__}: {str(exc)[:120]}")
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
        "usage": usage,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# 3.5) Human-in-the-loop review (interactive mode only)
# ---------------------------------------------------------------------------


def _review_claim_audit_summary(audit: dict) -> dict:
    """Compact claim-audit fields safe/compact enough for the review payload."""
    if not isinstance(audit, dict):
        return {}
    semantic = audit.get("semantic_verification") or {}
    issues = audit.get("issues") or []
    if not isinstance(issues, list):
        issues = [str(issues)]
    return {
        "metrics": audit.get("metrics") or {},
        "issues": issues[:20],
        "issue_count": len(issues),
        "semantic_status": (
            semantic.get("status") if isinstance(semantic, dict) else None
        ),
    }


def human_review_node(state: ReportState, settings: Settings) -> dict:
    """Final human review of the evaluated report before compilation.

    The graph is built with this node after the bounded evaluator/revision
    loop and before ``compile_report`` only when interactive mode is on. The
    first execution raises an interrupt (graph pauses, caller inspects state);
    on resume, ``interrupt()`` returns the caller's decision:

        {"action": "approve"}                          -> compile evaluated report
        {"action": "edit", "sections": [{"index": i, "body": ...}, ...]}
                                                         -> apply edits, refresh
                                                            summary/evaluation,
                                                            then compile
        {"action": "reject"}                           -> terminate the graph
                                                         without writing a report

    Sections are returned as the *full* ordered list so the index-based
    `_merge_sections` reducer replaces edited bodies in place. Reviewer edits
    set ``review_refresh_required`` so the graph regenerates the summary and
    reruns the evaluator/claim audit before compile, without another automatic
    revision pass after the final decision.
    """
    sections = order_sections(state.get("sections") or [])
    evaluation = state.get("report_evaluation") or {}
    rounds = int(state.get("revision_rounds") or 0)
    decision = interrupt(
        {
            "type": "final_report_review",
            "stage": "final",
            "message": (
                "Final review: evaluated report ready. Review the summary, "
                "quality evaluation, and sections, then approve, edit, or reject."
            ),
            "outline": state.get("outline") or {},
            "sections": sections,
            "summary": state.get("summary") or "",
            "report_evaluation": dict(evaluation),
            "revision_rounds": rounds,
            "claim_audit_summary": _review_claim_audit_summary(
                state.get("claim_audit") or {}
            ),
        }
    )

    out: dict = {
        "review_feedback": "",
        "review_rejected": False,
        "final_review_completed": True,
        "review_refresh_required": False,
        "review_metadata": {
            "action": "approve",
            "stage": "final",
            "feedback": "",
            "edited_indices": [],
            "approved": True,
            "rejected": False,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "evaluation_score_at_review": evaluation.get("score"),
            "revision_rounds_at_review": rounds,
        },
    }
    errors: list[str] = []
    metadata = dict(out["review_metadata"])
    if isinstance(decision, dict):
        if decision.get("feedback"):
            out["review_feedback"] = str(decision["feedback"]).strip()
            metadata["feedback"] = out["review_feedback"]
        action = str(decision.get("action") or "approve").strip().lower()
        metadata["action"] = action
        if action == "reject":
            out["review_rejected"] = True
            out["final_review_completed"] = False
            metadata["approved"] = False
            metadata["rejected"] = True
            _note(errors, "human review rejected the report")
        elif action not in ("approve", "edit"):
            out["review_rejected"] = True
            out["final_review_completed"] = False
            metadata["approved"] = False
            metadata["rejected"] = True
            _note(errors, f"human review invalid action {action!r}; rejecting report")
        else:
            edited = decision.get("sections") or []
            edits: dict[int, str] = {}
            for e in edited:
                if not isinstance(e, dict) or "index" not in e or "body" not in e:
                    continue
                try:
                    idx = int(e["index"])
                except (TypeError, ValueError):
                    _note(errors, f"human review ignored invalid section index {e.get('index')!r}")
                    continue
                body = str(e.get("body") or "").strip()
                if not body:
                    _note(errors, f"human review ignored empty section body for index {idx}")
                    continue
                edits[idx] = body
            if edits:
                known = {sec.get("index") for sec in sections if isinstance(sec.get("index"), int)}
                updated = []
                applied = 0
                applied_indices: list[int] = []
                for sec in sections:
                    idx = sec.get("index")
                    if isinstance(idx, int) and idx in edits:
                        updated.append(
                            {
                                **sec,
                                "body": edits[idx],
                                "human_reviewed": True,
                                "human_edited": True,
                            }
                        )
                        applied += 1
                        applied_indices.append(idx)
                    else:
                        updated.append({**sec, "human_reviewed": True})
                out["sections"] = updated
                metadata["edited_indices"] = sorted(applied_indices)
                if applied_indices:
                    out["review_refresh_required"] = True
                _note(errors, f"human review: {applied} section(s) edited by reviewer")
                unknown = set(edits) - known
                if unknown:
                    _note(errors, f"human review ignored unknown section index(es): {sorted(unknown)}")
            elif action == "edit":
                # Reviewer requested edits but supplied none; mark reviewed only.
                metadata["edited_indices"] = []
    out["review_metadata"] = metadata
    out["errors"] = errors
    _say(f"human review decision: {str(decision)[:120]}")
    return out


# ---------------------------------------------------------------------------
# 4) Executive summary
# ---------------------------------------------------------------------------


def _summary_validation_issues(summary: str, sources: list, settings: Settings) -> list[str]:
    """Return hard validation issues for an executive summary (word budget + grounding gates)."""
    issues: list[str] = []
    words = len((summary or "").split())
    if words < settings.summary_word_min or words > settings.summary_word_max:
        issues.append(
            f"summary is {words} words, outside "
            f"{settings.summary_word_min}-{settings.summary_word_max} word budget"
        )
    audit = verify_claims(
        [{"heading": "Executive Summary", "body": summary or ""}],
        sources,
        min_coverage=settings.citation_min_coverage,
        require_source_evidence=settings.require_source_evidence,
        min_overlap=settings.evidence_min_overlap,
        min_evidence_coverage=settings.evidence_min_coverage,
    )
    issues.extend(
        str(issue)
        for issue in audit.get("issues") or []
        if str(issue).startswith("error:")
    )
    return issues


def _summary_retry_prompt(base_prompt: str, issues: list[str], settings: Settings) -> str:
    feedback = "\n".join(f"- {issue[:200]}" for issue in issues[:6])
    return base_prompt + (
        "\n\nA reviewer checked the previous summary against the report evidence and "
        "flagged these issues:\n"
        + feedback
        + "\nRewrite the executive summary fixing every issue. Stay within "
        f"{settings.summary_word_min}-{settings.summary_word_max} words; cite only "
        "sources present in the digest and copy their facts and figures exactly."
    )


def synthesize_summary_node(state: ReportState, settings: Settings) -> dict:
    topic = state.get("topic", "")
    outline = state.get("outline") or {}
    sections = order_sections(state.get("sections") or [])
    sources = state.get("sources") or []
    title = outline.get("report_title", topic)
    errors: list[str] = []
    usage: dict = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    _say("synthesizing executive summary")

    digest = _build_summary_digest(
        sections, outline, settings.summary_digest_char_budget
    )

    summary = ""
    base_prompt = ""
    budget_reasons = _run_budget_status(state, settings)[0]
    if budget_reasons:
        _note(
            errors,
            f"summary LLM skipped: {'; '.join(budget_reasons)}; "
            "using deterministic structured fallback",
        )
    else:
        try:
            llm = get_llm_with_fallback(
                settings,
                max_tokens=settings.summary_max_tokens,
                node="synthesize_summary",
            )
            base_prompt = prompts.summary_prompt(
                topic,
                title,
                digest,
                settings.summary_word_min,
                settings.summary_word_max,
            )
            resp = llm.invoke(
                [
                    SystemMessage(prompts.SUMMARY_SYSTEM),
                    HumanMessage(base_prompt),
                ]
            )
            _add_usage(usage, _usage_of(resp))
            summary = content_text(resp).strip()
        except Exception as exc:  # noqa: BLE001
            _note(errors, f"summary generation failed: {type(exc).__name__}: {str(exc)[:160]}")

    issues: list[str] = []
    if summary:
        issues = _summary_validation_issues(summary, sources, settings)
        if issues and not budget_reasons:
            _note(errors, f"summary validation flagged: {'; '.join(issues[:3])}")
            try:
                retry_llm = get_llm_with_fallback(
                    settings,
                    max_tokens=settings.summary_max_tokens,
                    node="synthesize_summary",
                )
                retry_resp = retry_llm.invoke(
                    [
                        SystemMessage(prompts.SUMMARY_SYSTEM),
                        HumanMessage(
                            _summary_retry_prompt(base_prompt, issues, settings)
                        ),
                    ]
                )
                _add_usage(usage, _usage_of(retry_resp))
                retry_summary = content_text(retry_resp).strip()
                retry_issues = (
                    _summary_validation_issues(retry_summary, sources, settings)
                    if retry_summary
                    else ["empty summary"]
                )
                if retry_summary and len(retry_issues) < len(issues):
                    summary = retry_summary
                    issues = retry_issues
            except Exception as exc:  # noqa: BLE001
                _note(
                    errors,
                    f"summary retry failed: {type(exc).__name__}: {str(exc)[:160]}",
                )

    if not summary and sections:
        summary = _deterministic_summary_fallback(sections, outline, 900)
        _note(errors, "executive summary fell back to deterministic structured excerpt")
        issues = _summary_validation_issues(summary, sources, settings)

    if summary and issues:
        _note(
            errors,
            f"summary retained validation issues: {'; '.join(issues[:3])}",
        )

    return {"summary": summary, "usage": usage, "errors": errors}


# ---------------------------------------------------------------------------
# 4.5) Report-level evaluator + bounded revision loop (SOTA quality gate)
# ---------------------------------------------------------------------------


def _deterministic_evaluation(
    audit: dict,
    sections: list[dict],
    sources: list,
    settings: Settings,
    *,
    diagnostic_count: int = 0,
) -> dict:
    """Deterministic fallback evaluation derived from the unified rubric."""
    metrics = audit.get("metrics") or {}
    word_metrics = section_word_compliance(sections, settings)
    heading_info = heading_metrics(sections)
    source_info = source_metrics(sources)
    section_count_ok = (
        settings.min_sections <= len(sections) <= settings.max_sections
    )
    rubric = compute_rubric(
        metrics,
        section_count_ok=section_count_ok,
        word_compliance=float(word_metrics["word_compliance"]),
        heading_structure_ok=heading_info["heading_structure_ok"],
        unique_domains=int(source_info["unique_domains"]),
        diagnostic_count=diagnostic_count,
    )
    score = float(rubric["score"])
    issues = list(audit.get("issues") or [])
    claims = audit.get("claims") or []
    bad_by_heading: dict[str, int] = {}
    for claim in claims:
        if claim.get("status") in ("unverified", "uncited"):
            heading = str(claim.get("section") or "")
            bad_by_heading[heading] = bad_by_heading.get(heading, 0) + 1
    flagged: list[int] = []
    for pos, sec in enumerate(sections):
        heading = str(sec.get("heading") or f"Section {pos + 1}")
        if bad_by_heading.get(heading, 0) > 0:
            flagged.append(pos)
    flagged = flagged[: settings.evaluator_max_sections_to_revise]
    suggestions = ""
    if metrics.get("evidence_coverage", 0.0) < settings.evidence_min_coverage:
        suggestions = (
            f"Increase evidence coverage to at least "
            f"{settings.evidence_min_coverage:.0%}: cite retrieved sources with "
            "verbatim Quote entries and reduce unsupported [unverified] claims."
        )
    elif metrics.get("citation_coverage", 1.0) < settings.citation_min_coverage:
        suggestions = (
            f"Increase citation coverage to at least {settings.citation_min_coverage:.0%} "
            "and cite retrieved evidence."
        )
    elif metrics.get("supported_cited_ratio", 0.0) < 1.0:
        suggestions = (
            "Replace unsupported claims with claims backed by verbatim evidence "
            "quotes from retrieved sources, or mark them [unverified]."
        )
    if not suggestions and issues:
        suggestions = "Address the deterministic claim/evidence audit issues."
    return {
        "score": score,
        "rubric": rubric,
        "metrics": metrics,
        "issues": issues,
        "revise_sections": flagged,
        "suggestions": suggestions,
    }


def _format_audit_summary(audit: dict) -> str:
    metrics = audit.get("metrics") or {}
    lines = [
        f"citation_coverage={float(metrics.get('citation_coverage', 0.0) or 0.0):.0%}",
        f"evidence_coverage={float(metrics.get('evidence_coverage', 0.0) or 0.0):.0%}",
        f"supported_cited_ratio={float(metrics.get('supported_cited_ratio', 0.0) or 0.0):.0%}",
        f"prose_sentences={metrics.get('prose_sentences', 0)} "
        f"cited={metrics.get('cited_sentences', 0)} "
        f"supported={metrics.get('supported_sentences', 0)} "
        f"orphan_citations={metrics.get('orphan_citations', 0)}",
    ]
    semantic = audit.get("semantic_verification") or {}
    if semantic:
        lines.append(
            "semantic_verification="
            f"{semantic.get('status', 'disabled')} "
            f"checked={semantic.get('checked', 0)} "
            f"supported={semantic.get('supported', 0)} "
            f"rejected={semantic.get('rejected', 0)} "
            f"invalid={semantic.get('invalid', 0)} "
            f"exact_quotes={semantic.get('exact_quotes', 0)}"
        )
    issues = [str(i) for i in (audit.get("issues") or []) if str(i).strip()]
    if issues:
        lines.append("Audit issues:")
        lines.extend(f"- {issue[:220]}" for issue in issues[:20])
    claims = audit.get("claims") or []
    unsupported = [
        f"{c.get('section')}: {c.get('claim')[:140]}"
        for c in claims
        if c.get("status") in ("unverified", "uncited")
    ]
    if unsupported:
        lines.append("Unsupported/uncited claim samples:")
        lines.extend(f"- {sample}" for sample in unsupported[:10])
    return "\n".join(lines)


def _parse_evaluator_response(raw: Any, section_count: int, settings: Settings) -> dict | None:
    if not isinstance(raw, dict):
        return None
    try:
        score = float(raw.get("score"))
    except (TypeError, ValueError):
        return None
    score = max(0.0, min(10.0, score))
    issues = raw.get("issues") or []
    if not isinstance(issues, list):
        issues = [str(issues)]
    issues = [str(issue).strip() for issue in issues if str(issue).strip()][:10]
    suggestions = str(raw.get("suggestions") or "").strip()
    raw_flags = raw.get("revise_sections") or []
    if not isinstance(raw_flags, list):
        raw_flags = [raw_flags]
    flags: list[int] = []
    for item in raw_flags:
        try:
            idx = int(item)
        except (TypeError, ValueError):
            continue
        if 0 <= idx < section_count and idx not in flags:
            flags.append(idx)
    flags = flags[: settings.evaluator_max_sections_to_revise]
    return {
        "score": round(score, 2),
        "issues": issues,
        "revise_sections": flags,
        "suggestions": suggestions,
    }


def evaluate_report_node(state: ReportState, settings: Settings) -> dict:
    """Evaluate the complete report and flag sections for bounded revision.

    Combines deterministic claim/evidence metrics with an LLM report-level
    rubric score. The deterministic audit caps the score so grounding failures
    cannot be masked by a high LLM score. Falls back to deterministic scoring
    when the evaluator LLM fails or returns invalid JSON.
    """
    errors: list[str] = []
    usage: dict = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    sections = order_sections(state.get("sections") or [])
    outline = state.get("outline") or {}
    topic = state.get("topic", "")
    title = outline.get("report_title") or topic
    summary = state.get("summary") or ""
    sources = state.get("sources") or []
    rounds = int(state.get("revision_rounds") or 0)
    protected_human_sections = [
        pos
        for pos, sec in enumerate(sections)
        if isinstance(sec, dict)
        and sec.get("human_edited")
        and not settings.revise_human_edits
    ]

    audit, semantic_usage, semantic_errors = _claims_audit_with_semantics(
        sections,
        sources,
        settings,
        summary=summary,
        semantic_skip_reason="; ".join(_run_budget_status(state, settings)[0]),
    )
    budget_reasons = _run_budget_status(state, settings)[0]
    _add_usage(usage, semantic_usage)
    for err in semantic_errors:
        _note(errors, err)
    if budget_reasons:
        _note(errors, f"optional LLM stages skipped: {'; '.join(budget_reasons)}")
    diagnostic_count = len(state.get("errors") or []) + len(errors)
    deterministic = _deterministic_evaluation(
        audit,
        sections,
        sources,
        settings,
        diagnostic_count=diagnostic_count,
    )
    det_score = float(deterministic["score"])
    det_rubric = dict(deterministic.get("rubric") or {})
    det_metrics = dict(deterministic.get("metrics") or {})
    det_issues = list(deterministic["issues"])
    det_flags = list(deterministic["revise_sections"])
    det_suggestions = str(deterministic["suggestions"])

    if not settings.evaluator_enabled:
        evaluation = {
            "enabled": False,
            "status": "disabled",
            "score": det_score,
            "deterministic_score": det_score,
            "llm_score": None,
            "llm_advisory_score": None,
            "min_score": settings.evaluator_min_score,
            "issues": det_issues,
            "suggestions": det_suggestions,
            "revise_sections": [],
            "needs_revision": False,
            "protected_human_sections": protected_human_sections,
            "revision_rounds": rounds,
            "diagnostic_count": diagnostic_count,
            "metrics": det_metrics,
            "rubric": det_rubric,
        }
        return {"report_evaluation": evaluation, "claim_audit": audit, "usage": usage, "errors": errors}

    llm_score: float | None = None
    llm_issues: list[str] = []
    llm_flags: list[int] = []
    llm_suggestions = ""
    status = "llm"
    if budget_reasons:
        status = "fallback"
    else:
        try:
            overview = _build_summary_digest(
                sections, outline, settings.evaluator_overview_char_budget
            )
            audit_summary = _format_audit_summary(audit)
            llm = get_llm_with_fallback(
                settings,
                temperature=0.0,
                max_tokens=settings.evaluator_max_tokens,
                node="evaluate_report",
            )
            resp = llm.invoke(
                [
                    SystemMessage(prompts.REPORT_EVALUATOR_SYSTEM),
                    HumanMessage(
                        prompts.report_evaluator_prompt(
                            topic, title, overview, summary, audit_summary
                        )
                    ),
                ]
            )
            _add_usage(usage, _usage_of(resp))
            parsed = extract_json(content_text(resp))
            parsed_eval = _parse_evaluator_response(parsed, len(sections), settings)
            if parsed_eval is None:
                status = "fallback"
                _note(errors, "report evaluator returned invalid JSON; using deterministic score")
            else:
                llm_score = float(parsed_eval["score"])
                llm_issues = list(parsed_eval["issues"])
                llm_flags = list(parsed_eval["revise_sections"])
                llm_suggestions = str(parsed_eval["suggestions"])
        except Exception as exc:  # noqa: BLE001 - evaluator degrades to deterministic
            status = "fallback"
            _note(
                errors,
                f"report evaluator failed: {type(exc).__name__}: {str(exc)[:160]}",
            )

    # Unified rubric score governs report quality; the LLM evaluator score is
    # advisory (issues/flags/feedback) and cannot override deterministic
    # grounding gates or create score disagreement with the harness.
    final_score = det_score
    combined_issues: list[str] = []
    seen: set[str] = set()
    for issue in det_issues + llm_issues:
        text = str(issue).strip()
        if text and text not in seen:
            combined_issues.append(text)
            seen.add(text)
    flags: list[int] = []
    for idx in det_flags + llm_flags:
        if 0 <= idx < len(sections) and idx not in flags:
            flags.append(idx)
    # Protect human-edited sections from automatic evaluator revisions unless
    # explicitly allowed by settings.
    flags = [idx for idx in flags if idx not in protected_human_sections]
    flags = flags[: settings.evaluator_max_sections_to_revise]
    suggestions = llm_suggestions or det_suggestions
    needs_revision = bool(flags) and rounds < settings.evaluator_max_revision_rounds and (
        det_score < settings.evaluator_min_score
        or (llm_score is not None and llm_score < settings.evaluator_min_score)
    )
    evaluation = {
        "enabled": True,
        "status": status,
        "score": round(float(final_score), 2),
        "deterministic_score": det_score,
        "llm_score": llm_score,
        "llm_advisory_score": llm_score,
        "min_score": settings.evaluator_min_score,
        "issues": combined_issues,
        "suggestions": suggestions,
        "revise_sections": flags,
        "needs_revision": needs_revision,
        "protected_human_sections": protected_human_sections,
        "revision_rounds": rounds,
        "diagnostic_count": diagnostic_count,
        "metrics": det_metrics,
        "rubric": det_rubric,
    }
    if needs_revision:
        _say(
            f"report evaluator score {evaluation['score']:.2f} < "
            f"{settings.evaluator_min_score:.2f}; revising section(s) {flags}"
        )
    else:
        _say(f"report evaluator score {evaluation['score']:.2f}")
    return {
        "report_evaluation": evaluation,
        "claim_audit": audit,
        "usage": usage,
        "errors": errors,
    }


def _validate_revised_body(
    body: str,
    heading: str,
    word_min: int,
    word_max: int,
    sources: list,
    errors: list,
    idx: int,
) -> bool:
    if len(body) < 120:
        _note(errors, f"section {idx + 1} revision rejected: body too short ({len(body)} chars)")
        return False
    words = len(body.split())
    min_words = max(1, int(word_min * 0.8))
    max_words = max(min_words, int(word_max * 1.2))
    if not (min_words <= words <= max_words):
        _note(
            errors,
            f"section {idx + 1} revision rejected: {words} words outside "
            f"{min_words}-{max_words} budget",
        )
        return False
    cit_issues = [
        issue
        for issue in validate_citations(
            [{"heading": heading, "body": body}], sources
        )
        if issue.startswith("error:")
    ]
    if cit_issues:
        _note(errors, f"section {idx + 1} revision rejected: {cit_issues[0]}")
        return False
    return True


def revise_report_sections_node(state: ReportState, settings: Settings) -> dict:
    """Rewrite flagged sections from evaluator feedback; bounded by evaluator settings."""
    errors: list[str] = []
    usage: dict = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    sections = order_sections(state.get("sections") or [])
    outline = state.get("outline") or {}
    specs = outline.get("sections") or []
    packets = state.get("section_packets") or {}
    brief = (state.get("research_brief") or "")[: settings.brief_char_budget]
    sources = state.get("sources") or []
    topic = state.get("topic", "")
    title = outline.get("report_title") or topic
    evaluation = state.get("report_evaluation") or {}
    rounds = int(state.get("revision_rounds") or 0)
    audit = state.get("claim_audit") or {}

    targets: list[int] = []
    for raw in evaluation.get("revise_sections") or []:
        try:
            idx = int(raw)
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(sections) and idx not in targets:
            targets.append(idx)
    targets = targets[: settings.evaluator_max_sections_to_revise]
    protected_indices = {
        idx
        for idx, sec in enumerate(sections)
        if isinstance(sec, dict)
        and sec.get("human_edited")
        and not settings.revise_human_edits
    }
    skipped_protected = [idx for idx in targets if idx in protected_indices]
    if skipped_protected:
        _note(
            errors,
            f"revision skipped human-edited section(s) {skipped_protected} "
            "(protected by REPORT_REVISE_HUMAN_EDITS=false)",
        )
        targets = [idx for idx in targets if idx not in protected_indices]

    issues = evaluation.get("issues") or []
    base_feedback = str(evaluation.get("suggestions") or "").strip()
    if not base_feedback:
        base_feedback = "; ".join(str(i) for i in issues[:5]) or (
            "Improve grounding, coverage of the key points, and coherence."
        )

    updated = [dict(sec) for sec in sections]
    word_min, word_max = settings.section_words
    revised_count = 0
    budget_reasons = _run_budget_status(state, settings)[0]
    if targets and budget_reasons:
        _note(
            errors,
            f"revision LLM skipped: {'; '.join(budget_reasons)}; "
            "keeping drafted sections",
        )
    if targets and not budget_reasons:
        llm = get_llm_with_fallback(
            settings,
            max_tokens=settings.revise_max_tokens,
            node="revise_sections",
        )
        claims = audit.get("claims") or []
        for idx in targets:
            sec = updated[idx]
            heading = str(sec.get("heading") or f"Section {idx + 1}")
            raw_spec = specs[idx] if idx < len(specs) else {}
            spec = dict(raw_spec) if isinstance(raw_spec, dict) else {"heading": heading}
            spec.setdefault("heading", heading)
            packet = packets.get(str(idx)) or packets.get(idx) or brief
            others = [
                str(s.get("heading") or "")
                for pos, s in enumerate(specs)
                if pos != idx and isinstance(s, dict)
            ]
            bad_claims = [
                str(c.get("claim") or "")[:160]
                for c in claims
                if str(c.get("section") or "") == heading
                and c.get("status") in ("unverified", "uncited")
            ]
            feedback = base_feedback
            if bad_claims:
                feedback += (
                    " Unsupported/uncited claims to fix: "
                    + "; ".join(bad_claims[:3])
                )
            prompt = prompts.section_revision_prompt(
                topic,
                title,
                idx,
                len(updated),
                spec,
                others,
                packet,
                str(sec.get("body") or ""),
                feedback,
                word_min=word_min,
                word_max=word_max,
            )
            try:
                _say(f"revising section {idx + 1}: {heading}")
                resp = llm.invoke(
                    [
                        SystemMessage(prompts.REVISER_SYSTEM),
                        HumanMessage(prompt),
                    ]
                )
                _add_usage(usage, _usage_of(resp))
                new_body = _clean_section_body(content_text(resp), heading)
                if _validate_revised_body(
                    new_body,
                    heading,
                    word_min,
                    word_max,
                    sources,
                    errors,
                    idx,
                ):
                    updated[idx] = {
                        **sec,
                        "body": new_body,
                        "revised_by": "auto_revision",
                        "revision_round": rounds + 1,
                    }
                    revised_count += 1
            except Exception as exc:  # noqa: BLE001 - revision must not crash
                _note(
                    errors,
                    f"section {idx + 1} revision failed: "
                    f"{type(exc).__name__}: {str(exc)[:120]}",
                )
    _say(
        f"revision round {rounds + 1}: {revised_count} section(s) revised"
    )
    return {
        "sections": updated,
        "usage": usage,
        "errors": errors,
        "revision_rounds": rounds + 1,
    }


# ---------------------------------------------------------------------------
# 5) Compile (deterministic)
# ---------------------------------------------------------------------------


def compile_report_node(state: ReportState, settings: Settings) -> dict:
    _say("compiling final report")

    existing_audit = state.get("claim_audit")
    semantic_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    semantic_errors: list[str] = []
    budget_reasons = _run_budget_status(state, settings)[0]
    semantic_skip_reason = "; ".join(budget_reasons)
    ran_helper = False
    if (
        isinstance(existing_audit, dict)
        and existing_audit.get("metrics")
        and "semantic_verification" in existing_audit
    ):
        audit = existing_audit
    else:
        audit, semantic_usage, semantic_errors = _claims_audit_with_semantics(
            state.get("sections") or [],
            state.get("sources") or [],
            settings,
            summary=state.get("summary") or "",
            semantic_skip_reason=semantic_skip_reason,
        )
        ran_helper = True
    if ran_helper and budget_reasons and settings.semantic_verification_enabled:
        _note(
            state["errors"],
            f"compile optional verification skipped: {semantic_skip_reason}",
        )
    for err in semantic_errors:
        _note(state["errors"], err)
    if settings.claim_audit_enabled and audit.get("issues"):
        audit_issues = [str(issue).strip() for issue in audit["issues"] if str(issue).strip()]
        if audit_issues:
            summary = (
                f"claim audit: {len(audit_issues)} issue(s): "
                + "; ".join(issue[:200] for issue in audit_issues[:20])
            )
            _note(state["errors"], summary[:1600])

    evaluation = state.get("report_evaluation")
    updated_evaluation: dict | None = None
    render_state = cast(ReportState, dict(state))
    if isinstance(evaluation, dict):
        final_errors = state.get("errors") or []
        refreshed = _deterministic_evaluation(
            audit,
            order_sections(state.get("sections") or []),
            state.get("sources") or [],
            settings,
            diagnostic_count=len(final_errors),
        )
        updated_evaluation = {
            **evaluation,
            "score": refreshed["score"],
            "deterministic_score": refreshed["score"],
            "rubric": refreshed["rubric"],
            "metrics": refreshed["metrics"],
            "diagnostic_count": len(final_errors),
        }
        if state.get("final_review_completed"):
            pending_revision = bool(
                evaluation.get("needs_revision") or evaluation.get("revise_sections")
            )
            updated_evaluation["needs_revision"] = False
            updated_evaluation["revise_sections"] = []
            if state.get("review_refresh_required") and pending_revision:
                updated_evaluation["post_review_revision_skipped"] = True
        render_state["report_evaluation"] = updated_evaluation

    md = render_markdown(render_state, settings)
    paths = write_report_files(md, render_state, settings)
    for p in paths:
        _say(f"  wrote {p}")
    out = {
        "report_markdown": md,
        "output_paths": paths,
        "claim_audit": audit if settings.claim_audit_enabled else {},
        "usage": semantic_usage,
    }
    if updated_evaluation is not None:
        out["report_evaluation"] = updated_evaluation
    return out


# ---------------------------------------------------------------------------
# 6) Persist to database (best effort, non-fatal)
# ---------------------------------------------------------------------------


def _split_output_paths(paths: list[str]) -> tuple[str, str]:
    md_path = next((p for p in paths if str(p).endswith(".md")), "")
    html_path = next((p for p in paths if str(p).endswith(".html")), "")
    return md_path, html_path


def _settings_snapshot(settings: Settings) -> dict:
    """Non-secret settings snapshot stored for reproducibility/observability."""
    return {
        "model": settings.model,
        "base_url": settings.base_url,
        "fallback_enabled": bool(settings.fallback_base_url),
        "fallback_model": settings.fallback_model,
        "enable_thinking": settings.enable_thinking,
        "thinking_nodes": settings.thinking_nodes,
        "reasoning_efforts": settings.reasoning_efforts,
        "temperature": settings.temperature,
        "run_token_budget": settings.run_token_budget,
        "run_deadline_s": settings.run_deadline_s,
        "token_budgets": {
            "max_tokens": settings.max_tokens,
            "outline_max_tokens": settings.outline_max_tokens,
            "section_max_tokens": settings.section_max_tokens,
            "research_max_tokens": settings.research_max_tokens,
            "summary_max_tokens": settings.summary_max_tokens,
            "revise_max_tokens": settings.revise_max_tokens,
            "critic_max_tokens": settings.critic_max_tokens,
            "evaluator_max_tokens": settings.evaluator_max_tokens,
            "semantic_max_tokens": settings.semantic_max_tokens,
        },
        "grounding": {
            "claim_audit_enabled": settings.claim_audit_enabled,
            "citation_min_coverage": settings.citation_min_coverage,
            "evidence_min_overlap": settings.evidence_min_overlap,
            "evidence_min_coverage": settings.evidence_min_coverage,
            "require_source_evidence": settings.require_source_evidence,
            "semantic_verification_enabled": settings.semantic_verification_enabled,
            "semantic_max_claims": settings.semantic_max_claims,
            "semantic_evidence_char_budget": settings.semantic_evidence_char_budget,
        },
        "retrieval": {
            "enabled": settings.section_retrieval_enabled,
            "queries": settings.section_retrieval_queries,
            "fetch_top": settings.section_retrieval_fetch_top,
            "packet_char_budget": settings.section_packet_char_budget,
            "packet_source_limit": settings.section_packet_source_limit,
            "packet_quotes_per_source": settings.section_packet_quotes_per_source,
            "max_parallel": settings.section_retrieval_max_parallel,
        },
        "evaluator": {
            "enabled": settings.evaluator_enabled,
            "min_score": settings.evaluator_min_score,
            "overview_char_budget": settings.evaluator_overview_char_budget,
            "max_revision_rounds": settings.evaluator_max_revision_rounds,
            "max_sections_to_revise": settings.evaluator_max_sections_to_revise,
            "revise_human_edits": settings.revise_human_edits,
        },
        "critic": {
            "enabled": settings.critic_enabled,
            "min_score": settings.critic_min_score,
        },
        "pipeline": {
            "target_sections": settings.target_sections,
            "min_sections": settings.min_sections,
            "max_sections": settings.max_sections,
            "section_words": list(settings.section_words),
            "section_max_parallel": settings.section_max_parallel,
            "summary_digest_char_budget": settings.summary_digest_char_budget,
            "summary_word_min": settings.summary_word_min,
            "summary_word_max": settings.summary_word_max,
        },
        "web": {
            "web_search_results": settings.web_search_results,
            "web_fetch_max_chars": settings.web_fetch_max_chars,
            "web_fetch_max_bytes": settings.web_fetch_max_bytes,
        },
        "cache": {
            "llm_cache_enabled": settings.llm_cache_enabled,
            "web_cache_enabled": settings.web_cache_enabled,
        },
    }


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

    evaluation = state.get("report_evaluation") or {}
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
        "token_usage": json.dumps(state.get("usage") or {}, ensure_ascii=False),
        "claim_audit": state.get("claim_audit") or {},
        "report_evaluation": evaluation,
        "revision_rounds": int(
            state.get("revision_rounds")
            or evaluation.get("revision_rounds")
            or 0
        ),
        "retrieval_trace": state.get("retrieval_trace") or {},
        "settings_snapshot": _settings_snapshot(settings),
        "review_metadata": state.get("review_metadata") or {},
        "model": settings.model,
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
