"""Report evaluation and bounded revision concern for the report generation graph."""

from __future__ import annotations

import math
from typing import Any

from . import prompts
from .citations import validate_citations
from .config import Settings
from .json_utils import extract_json
from .llm import get_llm_with_fallback
from .rubric import (
    compute_rubric,
    heading_metrics,
    section_word_bounds,
    section_word_compliance,
    source_metrics,
)
from .stage_utils import (
    _note,
    _run_budget_status,
    _say,
    brief_excerpt,
    invoke_chat,
    make_node_llm,
    ordered_sections,
    revision_rounds,
)
from .state import ReportState
from .summary_helpers import _build_summary_digest
from .usage import add_usage as _add_usage, zero_usage
from .verification import claims_audit_with_semantics
from .writing_helpers import _clean_section_body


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


def _parse_evaluator_response(
    raw: Any, section_count: int, settings: Settings
) -> dict | None:
    if not isinstance(raw, dict):
        return None
    raw_score: Any = raw.get("score")
    if isinstance(raw_score, bool):
        return None
    try:
        score = float(raw_score)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(score):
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
        if isinstance(item, bool):
            continue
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
    usage: dict = zero_usage()
    sections = ordered_sections(state)
    outline = state.get("outline") or {}
    topic = state.get("topic", "")
    title = outline.get("report_title") or topic
    summary = state.get("summary") or ""
    sources = state.get("sources") or []
    rounds = revision_rounds(state)
    protected_human_sections = [
        pos
        for pos, sec in enumerate(sections)
        if isinstance(sec, dict)
        and sec.get("human_edited")
        and not settings.revise_human_edits
    ]

    audit, semantic_usage, semantic_errors = claims_audit_with_semantics(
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
        return {
            "report_evaluation": evaluation,
            "claim_audit": audit,
            "usage": usage,
            "errors": errors,
        }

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
            llm = make_node_llm(
                get_llm_with_fallback,
                settings,
                node="evaluate_report",
                max_tokens=settings.evaluator_max_tokens,
                temperature=0.0,
            )
            parsed = extract_json(
                invoke_chat(
                    llm,
                    prompts.REPORT_EVALUATOR_SYSTEM,
                    prompts.report_evaluator_prompt(
                        topic, title, overview, summary, audit_summary
                    ),
                    usage=usage,
                )
            )
            parsed_eval = _parse_evaluator_response(parsed, len(sections), settings)
            if parsed_eval is None:
                status = "fallback"
                _note(
                    errors,
                    "report evaluator returned invalid JSON; using deterministic score",
                )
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
        _note(
            errors,
            f"section {idx + 1} revision rejected: body too short ({len(body)} chars)",
        )
        return False
    words = len(body.split())
    min_words, max_words = section_word_bounds(word_min, word_max)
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
    usage: dict = zero_usage()
    sections = ordered_sections(state)
    outline = state.get("outline") or {}
    specs = outline.get("sections") or []
    packets = state.get("section_packets") or {}
    brief = brief_excerpt(state, settings)
    sources = state.get("sources") or []
    topic = state.get("topic", "")
    title = outline.get("report_title") or topic
    evaluation = state.get("report_evaluation") or {}
    rounds = revision_rounds(state)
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
        llm = make_node_llm(
            get_llm_with_fallback,
            settings,
            node="revise_sections",
            max_tokens=settings.revise_max_tokens,
        )
        claims = audit.get("claims") or []
        for idx in targets:
            sec = updated[idx]
            heading = str(sec.get("heading") or f"Section {idx + 1}")
            raw_spec = specs[idx] if idx < len(specs) else {}
            spec = (
                dict(raw_spec)
                if isinstance(raw_spec, dict)
                else {"heading": heading}
            )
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
                new_body = _clean_section_body(
                    invoke_chat(
                        llm,
                        prompts.REVISER_SYSTEM,
                        prompt,
                        usage=usage,
                    ),
                    heading,
                )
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
