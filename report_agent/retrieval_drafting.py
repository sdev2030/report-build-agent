"""Retrieval and section drafting concern for the report generation graph."""

from __future__ import annotations

import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from . import prompts
from .citations import SourceRegistry, canonicalize_url, validate_citations
from .config import Settings
from .json_utils import extract_json
from .llm import get_llm_with_fallback
from .retrieval_helpers import _section_query_list, build_section_packets
from .rubric import section_word_bounds
from .stage_utils import (
    _note,
    _say,
    brief_excerpt,
    invoke_chat,
    make_node_llm,
)
from .state import ReportState
from .tools.research import _web_fetch as fetch_web_page, _web_search as search_web_query
from .usage import zero_usage
from .writing_helpers import _clean_section_body, fallback_section_body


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
    critic_llm = make_node_llm(
        get_llm_with_fallback,
        settings,
        node="critic",
        max_tokens=settings.critic_max_tokens,
        temperature=0.0,
    )
    critique_text = invoke_chat(
        critic_llm,
        prompts.CRITIC_SYSTEM,
        prompts.critic_prompt(spec, body, word_min, word_max),
        usage=usage,
    )
    critique = extract_json(critique_text)
    if not isinstance(critique, dict):
        return body
    raw_score: Any = critique.get("score", 10)
    if isinstance(raw_score, bool):
        return body
    try:
        score = float(raw_score)
    except (TypeError, ValueError):
        return body
    if not math.isfinite(score):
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
        retry_text = invoke_chat(
            llm, prompts.SECTION_SYSTEM, retry_prompt, usage=usage
        )
        retry_body = _clean_section_body(retry_text, heading)
        if len(retry_body) >= 120:
            words = len(retry_body.split())
            min_words, max_words = section_word_bounds(word_min, word_max)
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


def _process_retrieval_section(
    idx: int,
    spec: object,
    *,
    topic: str,
    settings: Settings,
    registry: SourceRegistry,
    fetched_urls: set[str],
    attempted_urls: set[str],
    shared_lock: threading.Lock,
    errors: list[str],
) -> dict:
    """Search/fetch retrieval targets for one outline section and return its trace."""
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
    brief = brief_excerpt(state, settings)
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

        workers = max(
            1, min(settings.section_retrieval_max_parallel, len(sections))
        )
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                trace_sections = list(
                    pool.map(
                        lambda pair: _process_retrieval_section(
                            pair[0],
                            pair[1],
                            topic=topic,
                            settings=settings,
                            registry=registry,
                            fetched_urls=fetched_urls,
                            attempted_urls=attempted_urls,
                            shared_lock=shared_lock,
                            errors=errors,
                        ),
                        enumerate(sections),
                    )
                )
        else:
            trace_sections = [
                _process_retrieval_section(
                    idx,
                    spec,
                    topic=topic,
                    settings=settings,
                    registry=registry,
                    fetched_urls=fetched_urls,
                    attempted_urls=attempted_urls,
                    shared_lock=shared_lock,
                    errors=errors,
                )
                for idx, spec in enumerate(sections)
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
    usage: dict = zero_usage()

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
            llm = make_node_llm(
                get_llm_with_fallback,
                settings,
                max_tokens=settings.section_max_tokens,
                node="write_section",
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
            body = _clean_section_body(
                invoke_chat(
                    llm, prompts.SECTION_SYSTEM, base_prompt, usage=usage
                ),
                heading,
            )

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
                    _note(
                        errors,
                        f"section {idx + 1} critic failed: "
                        f"{type(exc).__name__}: {str(exc)[:120]}",
                    )
        except Exception as exc:  # noqa: BLE001
            _note(
                errors,
                f"section {idx + 1} writing failed: "
                f"{type(exc).__name__}: {str(exc)[:160]}",
            )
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
