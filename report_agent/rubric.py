"""Unified report quality rubric shared by the evaluator and harness.

Both the pipeline evaluator (deterministic fallback and LLM cap) and the
offline evaluation harness use these weights so a saved report has one
consistent quality score. Grounding is the dominant component and explicitly
weights quote-backed evidence coverage instead of merely declared provenance.
"""

from __future__ import annotations

from typing import Any

from .headings import heading_group_key

# Grounding weights sum to 7.0; structural weights sum to 4.0; max 10 after
# clamp minus a small diagnostic penalty (0-0.5).
WEIGHT_CITATION_COVERAGE = 2.5
WEIGHT_EVIDENCE_COVERAGE = 3.0
WEIGHT_SUPPORTED_RATIO = 1.5
SECTION_STRUCTURE_SCORE = 1.5
WORD_BUDGET_SCORE = 1.0
HEADING_STRUCTURE_SCORE = 0.5
MAX_DIVERSITY_SCORE = 1.0
MAX_ERROR_PENALTY = 0.5


def grade(score: float) -> str:
    if score >= 9.0:
        return "A"
    if score >= 8.0:
        return "B"
    if score >= 7.0:
        return "C"
    if score >= 5.0:
        return "D"
    return "F"


def section_word_bounds(word_min: int, word_max: int) -> tuple[int, int]:
    """Return the tolerated (min, max) section word bounds."""
    min_words = max(1, int(word_min * 0.8))
    max_words = max(min_words, int(word_max * 1.2))
    return min_words, max_words


def section_word_compliance(sections: list[dict], settings: Any) -> dict:
    word_min, word_max = settings.section_words
    min_words, max_words = section_word_bounds(word_min, word_max)
    total = 0
    compliant = 0
    words: list[int] = []
    for sec in sections:
        if not isinstance(sec, dict):
            continue
        body = str(sec.get("body") or "").strip()
        if not body:
            continue
        count = len(body.split())
        words.append(count)
        total += 1
        if min_words <= count <= max_words:
            compliant += 1
    compliance = compliant / total if total else 0.0
    return {
        "word_budget_min": min_words,
        "word_budget_max": max_words,
        "word_compliance": round(compliance, 4),
        "compliant_sections": compliant,
        "measured_sections": total,
        "median_words": sorted(words)[len(words) // 2] if words else 0,
    }


def heading_metrics(sections: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for sec in sections:
        if not isinstance(sec, dict):
            continue
        heading = heading_group_key(str(sec.get("heading") or ""))
        if heading:
            counts[heading] = counts.get(heading, 0) + 1
    duplicate_extra = sum(count - 1 for count in counts.values() if count > 1)
    return {
        "heading_count": len(counts),
        "duplicate_headings": duplicate_extra,
        "heading_structure_ok": duplicate_extra == 0,
    }


def source_metrics(sources: list[dict]) -> dict:
    from urllib.parse import urlparse

    domains: set[str] = set()
    retrieved = 0
    with_evidence = 0
    for src in sources:
        if not isinstance(src, dict):
            continue
        url = str(src.get("url") or "").strip()
        if url:
            try:
                host = urlparse(url).hostname or ""
            except ValueError:
                host = ""
            if host:
                domains.add(host.lower())
        state = str(src.get("read_state") or "discovered")
        if state in ("retrieved", "partial"):
            retrieved += 1
        if str(src.get("evidence") or "").strip():
            with_evidence += 1
    return {
        "source_count": len(sources),
        "retrieved_source_count": retrieved,
        "evidence_source_count": with_evidence,
        "unique_domains": len(domains),
    }


def compute_rubric(
    metrics: dict,
    *,
    section_count_ok: bool = True,
    word_compliance: float = 1.0,
    heading_structure_ok: bool = True,
    unique_domains: int = 5,
    diagnostic_count: int = 0,
) -> dict:
    """Compute the unified 0-10 report rubric from audit metrics."""
    citation_coverage = float(metrics.get("citation_coverage", 0.0) or 0.0)
    evidence_coverage = float(metrics.get("evidence_coverage", 0.0) or 0.0)
    supported_ratio = float(metrics.get("supported_cited_ratio", 0.0) or 0.0)

    grounding_score = (
        WEIGHT_CITATION_COVERAGE * citation_coverage
        + WEIGHT_EVIDENCE_COVERAGE * evidence_coverage
        + WEIGHT_SUPPORTED_RATIO * supported_ratio
    )
    section_score = SECTION_STRUCTURE_SCORE if section_count_ok else 0.0
    word_score = WORD_BUDGET_SCORE * float(word_compliance)
    heading_score = HEADING_STRUCTURE_SCORE if heading_structure_ok else 0.0
    diversity_score = min(MAX_DIVERSITY_SCORE, float(unique_domains) / 5.0)
    error_penalty = min(
        MAX_ERROR_PENALTY, MAX_ERROR_PENALTY * max(0, int(diagnostic_count)) / 5.0
    )
    score = round(
        max(
            1.0,
            min(
                10.0,
                grounding_score
                + section_score
                + word_score
                + heading_score
                + diversity_score
                - error_penalty,
            ),
        ),
        2,
    )
    return {
        "score": score,
        "grade": grade(score),
        "max_score": 10.0,
        "breakdown": {
            "grounding": round(grounding_score, 2),
            "section_structure": section_score,
            "word_budget": round(word_score, 2),
            "heading_structure": heading_score,
            "source_diversity": round(diversity_score, 2),
            "error_penalty": round(error_penalty, 2),
        },
        "weights": {
            "citation_coverage": WEIGHT_CITATION_COVERAGE,
            "evidence_coverage": WEIGHT_EVIDENCE_COVERAGE,
            "supported_cited_ratio": WEIGHT_SUPPORTED_RATIO,
            "section_structure": SECTION_STRUCTURE_SCORE,
            "word_budget": WORD_BUDGET_SCORE,
            "heading_structure": HEADING_STRUCTURE_SCORE,
            "source_diversity_max": MAX_DIVERSITY_SCORE,
            "error_penalty_max": MAX_ERROR_PENALTY,
        },
    }
