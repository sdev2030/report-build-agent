"""Quality evaluation harness for saved report records.

This module provides deterministic rubric metrics over persisted reports and a
benchmark runner over named topics. It is offline (no LLM/network): it reads
the report store and scores grounding, structure, word budgets, heading
duplication, source diversity, and diagnostics using the same claim/evidence
audit as the pipeline.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .citations import content_tokens, verify_claims
from .config import Settings
from .persistence import ReportStore
from .rubric import (
    compute_rubric,
    grade as _grade,
    heading_metrics as _heading_metrics,
    section_word_compliance as _section_word_compliance,
    source_metrics as _source_metrics,
)


@dataclass(frozen=True)
class BenchmarkTopic:
    """Expected quality criteria for a benchmark topic."""

    name: str
    topic: str
    min_sections: int = 3
    max_sections: int = 8
    min_source_count: int = 5
    min_retrieved_source_count: int = 5
    min_unique_domains: int = 5
    min_citation_coverage: float = 0.6
    min_evidence_coverage: float = 0.4
    min_supported_cited_ratio: float = 0.6
    min_word_compliance: float = 0.6
    min_rubric_score: float = 7.0
    min_keyword_coverage: float = 0.5
    keywords: tuple[str, ...] = field(default_factory=tuple)


BENCHMARK_TOPICS: tuple[BenchmarkTopic, ...] = (
    BenchmarkTopic(
        name="solid-state-batteries",
        topic="Solid-state battery technology and commercialization",
        keywords=("solid-state battery", "solid state battery", "batteries"),
        min_source_count=5,
        min_rubric_score=7.0,
    ),
    BenchmarkTopic(
        name="quantum-computing-2025",
        topic="The state of quantum computing in 2025",
        keywords=("quantum computing", "quantum processors", "quantum"),
        min_source_count=5,
        min_rubric_score=7.0,
    ),
)


def match_benchmark_topic(
    topic: str, specs: list[BenchmarkTopic] | tuple[BenchmarkTopic, ...] | None = None
) -> BenchmarkTopic | None:
    """Return the benchmark spec whose topic/keywords match *topic*."""
    topic_lower = (topic or "").strip().lower()
    if not topic_lower:
        return None
    specs = list(specs or BENCHMARK_TOPICS)
    for spec in specs:
        if spec.topic.strip().lower() in topic_lower or topic_lower in spec.topic.strip().lower():
            return spec
        for keyword in spec.keywords:
            if keyword.lower() in topic_lower:
                return spec
    return None


def _as_list(value: Any) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return parsed
        except ValueError:
            pass
    return []


def _as_dict(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    return {}


def _extract_executive_summary(markdown: str) -> str:
    """Extract the executive summary prose from rendered report markdown."""
    match = re.search(
        r"^## Executive Summary[ \t]*\n(.*?)(?=\n##[ \t]|\Z)",
        markdown or "",
        re.DOTALL | re.MULTILINE,
    )
    return match.group(1).strip() if match else ""


def _normalize_heading(heading: str) -> str:
    text = re.sub(r"^\s*\d+[.)]\s*", "", (heading or "").strip())
    return re.sub(r"\s+", " ", text).strip().lower()


def _evaluator_score_from_markdown(markdown: str) -> float | None:
    match = re.search(r"Quality evaluation:\s*([0-9]+(?:\.[0-9]+)?)/10", markdown or "")
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def _keyword_coverage(spec: BenchmarkTopic | None, title: str, sections: list[dict]) -> float:
    if spec is None:
        return 1.0
    topic_tokens = set(content_tokens(spec.topic))
    if not topic_tokens:
        return 1.0
    text_parts = [title]
    for sec in sections:
        if isinstance(sec, dict):
            text_parts.append(str(sec.get("heading") or ""))
            text_parts.append(str(sec.get("body") or ""))
    report_tokens = set(content_tokens(" ".join(text_parts)))
    matched = topic_tokens & report_tokens
    return round(len(matched) / len(topic_tokens), 4)


def evaluate_report_record(
    record: dict,
    settings: Settings | None = None,
    topic_spec: BenchmarkTopic | None = None,
) -> dict:
    """Evaluate a persisted report record against deterministic rubric metrics."""
    settings = settings or Settings()
    sections = [sec for sec in _as_list(record.get("sections")) if isinstance(sec, dict)]
    sources = [src for src in _as_list(record.get("sources")) if isinstance(src, dict)]
    errors = [str(e) for e in _as_list(record.get("errors"))]
    outline = _as_dict(record.get("outline"))
    markdown = str(record.get("markdown") or "")
    topic = str(record.get("topic") or "")
    spec = topic_spec or match_benchmark_topic(topic)

    persisted_audit = _as_dict(record.get("claim_audit"))
    if (
        persisted_audit.get("metrics")
        and isinstance(persisted_audit.get("claims"), list)
    ):
        audit = persisted_audit
    else:
        audit_sections = list(sections)
        summary_text = _extract_executive_summary(markdown)
        if summary_text:
            audit_sections.append(
                {"heading": "Executive Summary", "body": summary_text}
            )
        audit = verify_claims(
            audit_sections,
            sources,
            min_coverage=settings.citation_min_coverage,
            require_source_evidence=settings.require_source_evidence,
            min_overlap=settings.evidence_min_overlap,
            min_evidence_coverage=settings.evidence_min_coverage,
        )
    audit_metrics = audit.get("metrics") or {}
    citation_coverage = float(audit_metrics.get("citation_coverage", 0.0) or 0.0)
    evidence_coverage = float(audit_metrics.get("evidence_coverage", 0.0) or 0.0)
    supported_ratio = float(audit_metrics.get("supported_cited_ratio", 0.0) or 0.0)

    section_count = len(sections)
    min_sections = spec.min_sections if spec else settings.min_sections
    max_sections = spec.max_sections if spec else settings.max_sections
    section_count_ok = min_sections <= section_count <= max_sections

    word_metrics = _section_word_compliance(sections, settings)
    heading_metrics = _heading_metrics(sections)
    source_metrics = _source_metrics(sources)
    keyword_coverage = _keyword_coverage(spec, str(record.get("title") or ""), sections)
    evaluator_score = _evaluator_score_from_markdown(markdown)
    stored_evaluation = _as_dict(record.get("report_evaluation"))
    stored_rubric = _as_dict(stored_evaluation.get("rubric"))
    stored_evaluation_score = None
    for key in ("deterministic_score", "score"):
        try:
            if stored_rubric.get(key) is not None:
                stored_evaluation_score = float(stored_rubric[key])
                break
            if stored_evaluation.get(key) is not None:
                stored_evaluation_score = float(stored_evaluation[key])
                break
        except (TypeError, ValueError):
            continue

    claims = audit.get("claims") or []
    unverified_claims = sum(
        1 for claim in claims if claim.get("status") in ("unverified", "uncited")
    )
    # Unified rubric shared with the evaluator: grounding weights declared
    # provenance coverage, quote-backed evidence coverage, and support among
    # cited claims. Saved reports with persisted evaluator rubric data reuse
    # that score directly so harness and evaluator agree.
    computed_rubric = compute_rubric(
        audit_metrics,
        section_count_ok=section_count_ok,
        word_compliance=float(word_metrics["word_compliance"]),
        heading_structure_ok=heading_metrics["heading_structure_ok"],
        unique_domains=int(source_metrics["unique_domains"]),
        diagnostic_count=len(errors),
    )
    if stored_evaluation_score is not None:
        rubric_score = round(stored_evaluation_score, 2)
        breakdown = stored_rubric.get("breakdown") or computed_rubric["breakdown"]
        rubric_grade = _grade(rubric_score)
        rubric_source = "persisted_evaluation"
    else:
        rubric_score = computed_rubric["score"]
        breakdown = computed_rubric["breakdown"]
        rubric_grade = computed_rubric["grade"]
        rubric_source = "recomputed"

    criteria: dict[str, bool] = {
        "section_count": section_count_ok,
        "keyword_coverage": keyword_coverage >= (spec.min_keyword_coverage if spec else 0.5),
        "citation_coverage": citation_coverage >= (spec.min_citation_coverage if spec else settings.citation_min_coverage),
        "evidence_coverage": evidence_coverage >= (spec.min_evidence_coverage if spec else settings.evidence_min_coverage),
        "source_count": source_metrics["source_count"] >= (spec.min_source_count if spec else 5),
        "retrieved_source_count": source_metrics["retrieved_source_count"] >= (spec.min_retrieved_source_count if spec else 5),
        "source_diversity": source_metrics["unique_domains"] >= (spec.min_unique_domains if spec else 5),
        "supported_cited_ratio": supported_ratio >= (spec.min_supported_cited_ratio if spec else 0.6),
        "word_budget": float(word_metrics["word_compliance"]) >= (spec.min_word_compliance if spec else 0.6),
        "heading_structure": heading_metrics["heading_structure_ok"],
    }
    rubric_threshold = spec.min_rubric_score if spec else 7.0
    passed = rubric_score >= rubric_threshold and all(criteria.values())

    issues = list(audit.get("issues") or [])
    if not section_count_ok:
        issues.append(
            f"error: section count {section_count} outside expected {min_sections}-{max_sections}"
        )
    if heading_metrics["duplicate_headings"]:
        issues.append(
            f"error: {heading_metrics['duplicate_headings']} duplicate heading occurrence(s)"
        )
    if not criteria["keyword_coverage"]:
        issues.append(
            f"error: topic keyword coverage {keyword_coverage:.0%} below benchmark minimum"
        )
    if float(word_metrics["word_compliance"]) < (spec.min_word_compliance if spec else 0.6):
        issues.append(
            f"error: word budget compliance {word_metrics['word_compliance']:.0%} below threshold"
        )
    if not criteria["source_count"]:
        issues.append(
            f"error: source count {source_metrics['source_count']} below benchmark minimum"
        )
    if not criteria["retrieved_source_count"]:
        issues.append(
            f"error: retrieved source count {source_metrics['retrieved_source_count']} "
            "below benchmark minimum"
        )
    if not criteria["source_diversity"]:
        issues.append(
            f"error: unique source domains {source_metrics['unique_domains']} "
            "below benchmark minimum"
        )
    if not criteria["evidence_coverage"]:
        issues.append(
            f"error: evidence coverage {evidence_coverage:.0%} below benchmark minimum"
        )
    if not criteria["supported_cited_ratio"]:
        issues.append(
            f"error: supported cited claim ratio {supported_ratio:.0%} "
            "below benchmark minimum"
        )
    if errors:
        issues.append(f"error: {len(errors)} pipeline diagnostic(s) recorded")

    metrics = {
        "topic": topic,
        "title": str(record.get("title") or ""),
        "section_count": section_count,
        "source_count": source_metrics["source_count"],
        "retrieved_source_count": source_metrics["retrieved_source_count"],
        "evidence_source_count": source_metrics["evidence_source_count"],
        "unique_domains": source_metrics["unique_domains"],
        "prose_sentences": audit_metrics.get("prose_sentences", 0),
        "cited_sentences": audit_metrics.get("cited_sentences", 0),
        "supported_sentences": audit_metrics.get("supported_sentences", 0),
        "unverified_claims": unverified_claims,
        "citation_coverage": round(citation_coverage, 4),
        "evidence_coverage": round(evidence_coverage, 4),
        "supported_cited_ratio": round(supported_ratio, 4),
        "orphan_citations": audit_metrics.get("orphan_citations", 0),
        "word_compliance": float(word_metrics["word_compliance"]),
        "median_words": word_metrics["median_words"],
        "heading_count": heading_metrics["heading_count"],
        "duplicate_headings": heading_metrics["duplicate_headings"],
        "keyword_coverage": keyword_coverage,
        "diagnostic_count": len(errors),
        "evaluator_score": evaluator_score,
        "stored_evaluation_score": stored_evaluation_score,
        "stored_llm_score": stored_evaluation.get("llm_score"),
        "rubric_score_source": rubric_source,
    }
    rubric = {
        "score": rubric_score,
        "grade": rubric_grade,
        "threshold": rubric_threshold,
        "source": rubric_source,
        "breakdown": breakdown,
        "weights": computed_rubric.get("weights"),
        "criteria": criteria,
    }
    benchmark = None
    if spec is not None:
        benchmark = {
            "name": spec.name,
            "topic": spec.topic,
            "threshold": spec.min_rubric_score,
            "criteria_met": criteria,
        }
    return {
        "id": record.get("id"),
        "topic": topic,
        "title": str(record.get("title") or ""),
        "metrics": metrics,
        "rubric": rubric,
        "passed": passed,
        "issues": issues,
        "benchmark": benchmark,
    }


def _summary(evaluations: list[dict]) -> dict:
    if not evaluations:
        return {
            "report_count": 0,
            "passed_count": 0,
            "failed_count": 0,
            "mean_rubric_score": 0.0,
            "mean_citation_coverage": 0.0,
            "mean_evidence_coverage": 0.0,
        }
    scores = [float(ev["rubric"]["score"]) for ev in evaluations]
    coverages = [float(ev["metrics"]["citation_coverage"]) for ev in evaluations]
    evidence = [float(ev["metrics"]["evidence_coverage"]) for ev in evaluations]
    passed = sum(1 for ev in evaluations if ev["passed"])
    return {
        "report_count": len(evaluations),
        "passed_count": passed,
        "failed_count": len(evaluations) - passed,
        "mean_rubric_score": round(sum(scores) / len(scores), 2),
        "mean_citation_coverage": round(sum(coverages) / len(coverages), 4),
        "mean_evidence_coverage": round(sum(evidence) / len(evidence), 4),
    }


def evaluate_saved_reports(
    db_path: str | Path = "reports.db",
    settings: Settings | None = None,
    specs: list[BenchmarkTopic] | tuple[BenchmarkTopic, ...] | None = None,
) -> dict:
    """Evaluate every persisted report in the SQLite store."""
    settings = settings or Settings()
    store = ReportStore(db_path)
    evaluations: list[dict] = []
    try:
        rows = store.list_reports(limit=1_000_000, offset=0)
        for row in rows:
            record = store.get_report(int(row["id"]))
            if record is None:
                continue
            spec = match_benchmark_topic(str(record.get("topic") or ""), specs)
            evaluations.append(evaluate_report_record(record, settings, spec))
    finally:
        store.close()
    summary = _summary(evaluations)
    return {
        "db_path": str(db_path),
        "summary": summary,
        "evaluations": evaluations,
    }


def run_benchmark(
    db_path: str | Path = "reports.db",
    settings: Settings | None = None,
    specs: list[BenchmarkTopic] | tuple[BenchmarkTopic, ...] | None = None,
) -> dict:
    """Evaluate saved reports and report pass/fail/missing status per benchmark topic."""
    specs_list = list(specs or BENCHMARK_TOPICS)
    result = evaluate_saved_reports(db_path, settings, specs_list)
    evaluations = result["evaluations"]
    topics: list[dict] = []
    for spec in specs_list:
        matched = [
            ev
            for ev in evaluations
            if ev.get("benchmark") and ev["benchmark"]["name"] == spec.name
        ]
        if not matched:
            status = "missing"
        elif all(ev["passed"] for ev in matched):
            status = "passed"
        else:
            status = "failed"
        topics.append(
            {
                "name": spec.name,
                "topic": spec.topic,
                "status": status,
                "report_ids": [ev.get("id") for ev in matched],
                "best_rubric_score": max(
                    (float(ev["rubric"]["score"]) for ev in matched), default=None
                ),
                "threshold": spec.min_rubric_score,
            }
        )
    passed_topics = [t["name"] for t in topics if t["status"] == "passed"]
    failed_topics = [t["name"] for t in topics if t["status"] == "failed"]
    missing_topics = [t["name"] for t in topics if t["status"] == "missing"]
    result["benchmark"] = {
        "passed": len(failed_topics) == 0 and len(missing_topics) == 0,
        "passed_topics": passed_topics,
        "failed_topics": failed_topics,
        "missing_topics": missing_topics,
        "topics": topics,
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="report-agent-eval",
        description="Evaluate saved reports against deterministic quality rubric benchmarks.",
    )
    parser.add_argument("--db", default="reports.db", help="SQLite report store path")
    parser.add_argument(
        "--compact",
        action="store_true",
        help="emit compact one-line JSON instead of pretty JSON",
    )
    args = parser.parse_args(argv)
    result = run_benchmark(args.db)
    indent = None if args.compact else 2
    print(json.dumps(result, indent=indent, ensure_ascii=False))
    return 0 if result["benchmark"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
