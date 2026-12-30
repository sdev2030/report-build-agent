"""Semantic claim-evidence verification and exact-quote ledger enrichment.

The deterministic audit (:func:`citations.verify_claims`) is fast and
reproducible, but lexical token overlap cannot reliably distinguish semantic
entailment from coincidental word overlap. This module adds a bounded LLM
entailment pass over cited claims and cited source evidence:

- each cited claim is checked against passages/quotes from its cited sources;
- the verifier must return an exact verbatim quote copied from the cited
  source evidence (validated against the full evidence ledger, not trusted);
- deterministic support is overridden by semantic rejection, and a claim that
  lacks lexical overlap but has an exact entailed quote is promoted to
  supported with an audit-trail quote entry (`verified_by: "semantic"`);
- failures degrade gracefully to the deterministic audit without failing the
  pipeline.

The resulting audit keeps an exact quote ledger per claim plus a
``semantic_verification`` summary block.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from . import prompts
from .citations import select_evidence_quotes, verify_claims_for_settings
from .config import Settings
from .json_utils import extract_json
from .llm import content_text, get_llm_with_fallback
from .usage import add_usage as _add_usage, usage_of as _usage_of, zero_usage

_NORMALIZE_WS_RE = re.compile(r"\s+")


def _normalize_ws(text: str) -> str:
    return _NORMALIZE_WS_RE.sub(" ", text or "").strip()


def _coerce_supported(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"true", "1", "yes", "supported"}


def _quote_in_evidence(quote: str, evidence: str) -> bool:
    """Require a verbatim, non-truncated quote inside the evidence text."""
    q = _normalize_ws(quote).strip().strip('"').strip("'")
    if not q or q.endswith("...") or q.endswith("…"):
        return False
    if len(re.findall(r"[A-Za-z0-9]+", q)) < 4:
        return False
    ev = _normalize_ws(evidence)
    return q in ev


def _cited_claim_indices(audit: dict) -> list[int]:
    claims = audit.get("claims") or []
    indices: list[int] = []
    for idx, claim in enumerate(claims):
        if isinstance(claim, dict) and claim.get("source_ids"):
            indices.append(idx)
    return indices


def _build_items(
    audit: dict,
    sources_by_id: dict[int, dict],
    indices: list[int],
    settings: Settings,
) -> list[dict]:
    claims = audit.get("claims") or []
    per_claim_budget = max(
        500,
        settings.semantic_evidence_char_budget // max(1, len(indices)),
    )
    items: list[dict] = []
    for idx in indices:
        claim = claims[idx]
        claim_text = str(claim.get("claim") or "")
        cited: list[dict] = []
        for raw_sid in claim.get("source_ids") or []:
            try:
                sid = int(raw_sid)
            except (TypeError, ValueError):
                cited.append(
                    {"id": 0, "missing": True, "read_state": "missing",
                     "evidence_excerpt": "", "quote_candidates": []}
                )
                continue
            src = sources_by_id.get(sid)
            if src is None:
                cited.append(
                    {"id": sid, "missing": True, "read_state": "missing",
                     "evidence_excerpt": "", "quote_candidates": []}
                )
                continue
            evidence = str(src.get("evidence") or "").strip()
            state = str(src.get("read_state") or "discovered")
            candidates = (
                select_evidence_quotes(
                    evidence, claim_text, limit=3, min_overlap=0.15
                )
                if evidence and state in ("retrieved", "partial")
                else []
            )
            cited.append(
                {
                    "id": sid,
                    "title": str(src.get("title") or src.get("url") or ""),
                    "url": str(src.get("url") or ""),
                    "read_state": state,
                    "evidence_excerpt": evidence[:per_claim_budget],
                    "quote_candidates": candidates,
                }
            )
        items.append({"claim_index": idx, "claim": claim_text, "cited_sources": cited})
    return items


def _parse_batch_response(
    raw: Any,
    batch_indices: set[int],
    claims: list[dict],
    sources_by_id: dict[int, dict],
) -> tuple[dict[int, dict], int]:
    """Parse and validate one verifier batch response.

    Returns (valid_results_by_claim_index, invalid_item_count).
    """
    if isinstance(raw, dict):
        entries = raw.get("verifications")
    elif isinstance(raw, list):
        entries = raw
    else:
        entries = None
    if not isinstance(entries, list):
        return {}, 1
    results: dict[int, dict] = {}
    invalid = 0
    for entry in entries:
        if not isinstance(entry, dict):
            invalid += 1
            continue
        try:
            idx = int(entry.get("claim_index"))
        except (TypeError, ValueError):
            invalid += 1
            continue
        if idx not in batch_indices or idx in results:
            invalid += 1
            continue
        claim = claims[idx]
        claim_ids: list[int] = []
        for raw_sid in claim.get("source_ids") or []:
            try:
                claim_ids.append(int(raw_sid))
            except (TypeError, ValueError):
                continue
        supported = _coerce_supported(entry.get("supported"))
        reason = str(entry.get("reason") or "").strip()[:240]
        quote_raw = str(entry.get("quote") or "").strip()
        quote_norm = _normalize_ws(quote_raw).strip().strip('"').strip("'")
        source_id: int | None = None
        if supported:
            for sid in claim_ids:
                src = sources_by_id.get(sid)
                if src is None:
                    continue
                evidence = str(src.get("evidence") or "")
                if _quote_in_evidence(quote_raw, evidence):
                    source_id = sid
                    break
        if supported and source_id is not None:
            results[idx] = {
                "supported": True,
                "quote": quote_norm,
                "source_id": source_id,
                "reason": reason or "evidence entails claim",
            }
        else:
            if supported and source_id is None:
                reason = (
                    reason or
                    "returned quote is not verbatim in the cited evidence"
                )
                invalid += 1
            results[idx] = {
                "supported": False,
                "quote": "",
                "source_id": None,
                "reason": reason or "cited evidence does not entail claim",
            }
    missing = batch_indices - set(results)
    invalid += len(missing)
    return results, invalid


def _recompute_metrics_and_gates(
    audit: dict, settings: Settings
) -> dict:
    claims = audit.get("claims") or []
    metrics = audit.setdefault("metrics", {})
    prose = int(metrics.get("prose_sentences") or len(claims))
    cited = sum(1 for c in claims if isinstance(c, dict) and c.get("source_ids"))
    declared = sum(
        1 for c in claims
        if isinstance(c, dict) and c.get("status") != "uncited"
    )
    supported = sum(
        1
        for c in claims
        if isinstance(c, dict)
        and c.get("source_ids")
        and c.get("status") == "supported"
        and c.get("supported")
    )
    evidence_coverage = supported / prose if prose else 0.0
    supported_cited_ratio = supported / cited if cited else 0.0
    citation_coverage = declared / prose if prose else 1.0
    metrics.update(
        {
            "prose_sentences": prose,
            "cited_sentences": cited,
            "declared_sentences": declared,
            "supported_sentences": supported,
            "uncited_sentences": max(0, prose - declared),
            "citation_coverage": round(citation_coverage, 4),
            "evidence_coverage": round(evidence_coverage, 4),
            "supported_cited_ratio": round(supported_cited_ratio, 4),
        }
    )
    issues = audit.setdefault("issues", [])
    # Drop stale deterministic evidence-coverage errors before re-evaluating
    # the gate with semantic-verification-adjusted support counts.
    issues[:] = [
        issue for issue in issues
        if not str(issue).startswith("error: evidence coverage")
    ]
    if (
        prose
        and settings.evidence_min_coverage > 0
        and evidence_coverage < settings.evidence_min_coverage
    ):
        issues.append(
            f"error: evidence coverage {evidence_coverage:.0%} below threshold "
            f"{settings.evidence_min_coverage:.0%} ({supported}/{prose} prose "
            "sentences supported by verbatim quotes)"
        )
    return metrics


def verify_claims_semantically(
    sources: list[dict],
    audit: dict,
    settings: Settings,
) -> dict:
    """Run a bounded LLM entailment pass and enrich the deterministic audit.

    Returns ``{"audit": enriched_audit, "usage": usage, "errors": errors}``.
    When disabled or when there are no cited claims, the deterministic audit
    is returned unchanged apart from a ``semantic_verification`` summary.
    """
    enriched = copy.deepcopy(audit) if isinstance(audit, dict) else {}
    usage = zero_usage()
    errors: list[str] = []
    summary = {
        "enabled": False,
        "status": "disabled",
        "checked": 0,
        "supported": 0,
        "rejected": 0,
        "invalid": 0,
        "exact_quotes": 0,
    }

    if not settings.semantic_verification_enabled:
        enriched["semantic_verification"] = summary
        return {"audit": enriched, "usage": usage, "errors": errors}

    summary["enabled"] = True
    claims = enriched.get("claims") or []
    indices = _cited_claim_indices(enriched)
    if not indices:
        summary["status"] = "skipped"
        enriched["semantic_verification"] = summary
        return {"audit": enriched, "usage": usage, "errors": errors}

    sources_by_id = {
        int(src.get("id")): src
        for src in (sources or [])
        if isinstance(src, dict) and src.get("id") is not None
    }

    results: dict[int, dict] = {}
    invalid_total = 0
    batch_failures = 0
    batches = [
        indices[i : i + settings.semantic_max_claims]
        for i in range(0, len(indices), settings.semantic_max_claims)
    ]
    for batch in batches:
        batch_indices = set(batch)
        items = _build_items(enriched, sources_by_id, batch, settings)
        payload_json = json.dumps(
            {"topic": "", "claims": items}, ensure_ascii=False
        )
        prompt = prompts.semantic_verification_prompt(payload_json)
        try:
            llm = get_llm_with_fallback(
                settings,
                temperature=0.0,
                max_tokens=settings.semantic_max_tokens,
                node="semantic_verify",
            )
            resp = llm.invoke(
                [
                    SystemMessage(prompts.SEMANTIC_VERIFIER_SYSTEM),
                    HumanMessage(prompt),
                ]
            )
            _add_usage(usage, _usage_of(resp))
            parsed = extract_json(content_text(resp))
        except Exception as exc:  # noqa: BLE001 - verifier degrades gracefully
            batch_failures += 1
            errors.append(
                "semantic claim verification failed: "
                f"{type(exc).__name__}: {str(exc)[:160]}"
            )
            continue
        if parsed is None:
            batch_failures += 1
            errors.append("semantic claim verifier returned invalid JSON")
            continue
        batch_results, invalid = _parse_batch_response(
            parsed, batch_indices, claims, sources_by_id
        )
        invalid_total += invalid
        if not batch_results:
            batch_failures += 1
            errors.append("semantic claim verifier returned no usable results")
            continue
        results.update(batch_results)

    if batch_failures and not results:
        summary["status"] = "fallback"
        enriched["semantic_verification"] = summary
        errors.append("semantic claim verification unavailable; deterministic audit retained")
        return {"audit": enriched, "usage": usage, "errors": errors}

    summary["status"] = "partial" if batch_failures else "llm"
    summary["invalid"] = invalid_total

    issues = enriched.setdefault("issues", [])
    semantic_supported = 0
    semantic_rejected = 0
    exact_quotes = 0
    for idx, result in results.items():
        if idx < 0 or idx >= len(claims):
            continue
        claim = claims[idx]
        claim_text = str(claim.get("claim") or "")
        prefix = repr(claim_text[:100])
        claim["semantic_checked"] = True
        claim["semantic_supported"] = bool(result["supported"])
        claim["semantic_reason"] = str(result.get("reason") or "")
        claim["semantic_source_id"] = result.get("source_id")
        claim["semantic_quote"] = result.get("quote") if result["supported"] else ""
        if result["supported"] and result.get("quote"):
            claim["supported"] = True
            claim["status"] = "supported"
            quotes = claim.setdefault("quotes", [])
            entry = {
                "source_id": result["source_id"],
                "quote": result["quote"],
                "verified_by": "semantic",
            }
            if not any(
                q.get("source_id") == entry["source_id"]
                and q.get("quote") == entry["quote"]
                for q in quotes
                if isinstance(q, dict)
            ):
                quotes.append(entry)
            issues[:] = [
                issue for issue in issues
                if not (
                    "without a verbatim supporting quote" in str(issue)
                    and prefix in str(issue)
                )
            ]
            semantic_supported += 1
            exact_quotes += 1
        else:
            was_supported = (
                bool(claim.get("supported"))
                or str(claim.get("status") or "") == "supported"
            )
            claim["supported"] = False
            claim["status"] = "unverified"
            claim["quotes"] = []
            semantic_rejected += 1
            reason = str(result.get("reason") or "semantic verifier rejected claim")
            if was_supported:
                issues.append(
                    f"warning: semantic verifier rejected claim in section "
                    f"'{claim.get('section')}': {claim_text[:100]!r} ({reason})"
                )
            else:
                issues.append(
                    f"warning: semantic verifier did not support claim in section "
                    f"'{claim.get('section')}': {claim_text[:100]!r} ({reason})"
                )

    summary["checked"] = len(results)
    summary["supported"] = semantic_supported
    summary["rejected"] = semantic_rejected
    summary["exact_quotes"] = exact_quotes
    enriched["semantic_verification"] = summary
    _recompute_metrics_and_gates(enriched, settings)
    return {"audit": enriched, "usage": usage, "errors": errors}


def claims_audit_with_semantics(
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
    audit = verify_claims_for_settings(
        sections, sources, settings, summary=summary, include_summary=False
    )
    usage = zero_usage()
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
            result = verify_claims_semantically(sources, audit, settings)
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
