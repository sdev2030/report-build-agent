"""Executive summary synthesis and final human review concern."""

from __future__ import annotations

from datetime import datetime

from langgraph.types import interrupt

from . import prompts
from .citations import verify_claims_for_settings
from .config import Settings
from .llm import get_llm_with_fallback
from .stage_utils import (
    _note,
    _run_budget_status,
    _say,
    invoke_chat,
    make_node_llm,
    ordered_sections,
    revision_rounds,
)
from .state import ReportState
from .summary_helpers import (
    _build_summary_digest,
    _deterministic_summary_fallback,
)
from .usage import zero_usage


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


def human_review_node(state: ReportState) -> dict:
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
    sections = ordered_sections(state)
    evaluation = state.get("report_evaluation") or {}
    rounds = revision_rounds(state)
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
                known = {
                    sec.get("index")
                    for sec in sections
                    if isinstance(sec.get("index"), int)
                }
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
                    _note(
                        errors,
                        f"human review ignored unknown section index(es): {sorted(unknown)}",
                    )
            elif action == "edit":
                # Reviewer requested edits but supplied none; mark reviewed only.
                metadata["edited_indices"] = []
    else:
        out["review_rejected"] = True
        out["final_review_completed"] = False
        metadata["action"] = "invalid"
        metadata["approved"] = False
        metadata["rejected"] = True
        _note(
            errors,
            f"human review resume payload was not an object "
            f"({type(decision).__name__}); rejecting report",
        )
    out["review_metadata"] = metadata
    out["errors"] = errors
    _say(f"human review decision: {str(decision)[:120]}")
    return out


def _summary_validation_issues(
    summary: str, sources: list, settings: Settings
) -> list[str]:
    """Return hard validation issues for an executive summary (word budget + grounding gates)."""
    issues: list[str] = []
    words = len((summary or "").split())
    if words < settings.summary_word_min or words > settings.summary_word_max:
        issues.append(
            f"summary is {words} words, outside "
            f"{settings.summary_word_min}-{settings.summary_word_max} word budget"
        )
    audit = verify_claims_for_settings(
        [],
        sources,
        settings,
        summary=summary or "",
        include_summary=True,
    )
    issues.extend(
        str(issue)
        for issue in audit.get("issues") or []
        if str(issue).startswith("error:")
    )
    return issues


def _summary_retry_prompt(
    base_prompt: str, issues: list[str], settings: Settings
) -> str:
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
    sections = ordered_sections(state)
    sources = state.get("sources") or []
    title = outline.get("report_title", topic)
    errors: list[str] = []
    usage: dict = zero_usage()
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
            llm = make_node_llm(
                get_llm_with_fallback,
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
            summary = invoke_chat(
                llm, prompts.SUMMARY_SYSTEM, base_prompt, usage=usage
            ).strip()
        except Exception as exc:  # noqa: BLE001
            _note(
                errors,
                f"summary generation failed: {type(exc).__name__}: {str(exc)[:160]}",
            )

    issues: list[str] = []
    if summary:
        issues = _summary_validation_issues(summary, sources, settings)
        if issues and not budget_reasons:
            _note(errors, f"summary validation flagged: {'; '.join(issues[:3])}")
            try:
                retry_llm = make_node_llm(
                    get_llm_with_fallback,
                    settings,
                    max_tokens=settings.summary_max_tokens,
                    node="synthesize_summary",
                )
                retry_text = invoke_chat(
                    retry_llm,
                    prompts.SUMMARY_SYSTEM,
                    _summary_retry_prompt(base_prompt, issues, settings),
                    usage=usage,
                )
                retry_summary = retry_text.strip()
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
