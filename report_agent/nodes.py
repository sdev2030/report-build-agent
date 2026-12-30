"""Pipeline node compatibility facade.

Node implementations are owned by concern modules; compile/persist remain here
until the compile_persist extraction milestone. Public names are re-exported for
graph.py, CLI/API callers, and existing tests.
"""

from __future__ import annotations

import json
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import cast

from .config import Settings
from .evaluation_revision import (
    _deterministic_evaluation,
    evaluate_report_node,
    revise_report_sections_node,
)
from .outline import fallback_outline, normalize_outline
from .persistence import ReportStore
from .report import render_markdown, report_title, write_report_files
from .research_outline import plan_outline_node, research_node
from .retrieval_drafting import (
    _critic_maybe_retry,
    retrieve_evidence_node,
    write_section_node,
)
from .retrieval_helpers import build_section_packets
from .stage_utils import _note, _run_budget_status, _say, ordered_sections
from .state import ReportState
from .summary_helpers import (
    _build_summary_digest,
    _deterministic_summary_fallback,
    _select_salient_sentences,
)
from .summary_review import human_review_node, synthesize_summary_node
from .usage import zero_usage
from .verification import claims_audit_with_semantics as _claims_audit_with_semantics
from .writing_helpers import (
    _clean_section_body,
    _strip_leading_section_heading,
)

# Private helpers re-exported from nodes for existing callers/tests.
_REEXPORTED_HELPERS = (
    _select_salient_sentences,
    _deterministic_summary_fallback,
    _build_summary_digest,
    _strip_leading_section_heading,
    _clean_section_body,
    fallback_outline,
    normalize_outline,
    plan_outline_node,
    research_node,
    retrieve_evidence_node,
    write_section_node,
    human_review_node,
    synthesize_summary_node,
    evaluate_report_node,
    revise_report_sections_node,
    _critic_maybe_retry,
    build_section_packets,
    _run_budget_status,
)


def compile_report_node(state: ReportState, settings: Settings) -> dict:
    _say("compiling final report")

    existing_audit = state.get("claim_audit")
    semantic_usage = zero_usage()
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
        audit_issues = [
            str(issue).strip()
            for issue in audit["issues"]
            if str(issue).strip()
        ]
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
            ordered_sections(state),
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
                evaluation.get("needs_revision")
                or evaluation.get("revise_sections")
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


_SETTINGS_SNAPSHOT_SECRET_FIELDS = frozenset(
    {"api_key", "fallback_api_key", "api_token"}
)


def _settings_snapshot(settings: Settings) -> dict:
    """Non-secret settings snapshot auto-derived for reproducibility/observability.

    Every Settings dataclass field is persisted except explicit credential fields,
    so new configuration knobs are included automatically without hand-mapping.
    """
    return {
        field.name: getattr(settings, field.name)
        for field in fields(settings)
        if field.name not in _SETTINGS_SNAPSHOT_SECRET_FIELDS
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
    sections = ordered_sections(state)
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
        "title": report_title(state),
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
        _note(
            errors,
            f"report persistence failed: {type(exc).__name__}: {str(exc)[:160]}",
        )
        return {"errors": errors}
