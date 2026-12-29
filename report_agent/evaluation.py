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
from urllib.parse import urlparse

from .citations import content_tokens, verify_claims
from .config import Settings
from .persistence import ReportStore


@dataclass(frozen=True)
class BenchmarkTopic:
    """Expected quality criteria for a benchmark topic."""

    name: str
    topic: str
    min_sections: int = 3
    max_sections: int = 8
    min_source_count: int = 5
    min_citation_coverage: float = 0.6
    min_evidence_coverage: float = 0.5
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
    BenchmarkTopic(
        name="fusion-energy",
        topic="Fusion energy technology and outlook",
        keywords=("fusion energy", "fusion"),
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


def _normalize_heading(heading: str) -> str:
    text = re.sub(r"^\s*\d+[.)]\s*", "", (heading or "").strip())
    return re.sub(r"\s+", " ", text).strip().lower()


def _section_word_compliance(sections: list[dict], settings: Settings) -> dict:
    word_min, word_max = settings.section_words
    min_words = max(1, int(word_min * 0.8))
    max_words = max(min_words, int(word_max * 1.2))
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


def _heading_metrics(sections: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for sec in sections:
        if not isinstance(sec, dict):
            continue
        heading = _normalize_heading(str(sec.get("heading") or ""))
        if heading:
            counts[heading] = counts.get(heading, 0) + 1
    duplicate_extra = sum(count - 1 for count in counts.values() if count > 1)
    return {
        "heading_count": len(counts),
        "duplicate_headings": duplicate_extra,
        "heading_structure_ok": duplicate_extra == 0,
    }


def _source_metrics(sources: list[dict]) -> dict:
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


def _grade(score: float) -> str:
    if score >= 9.0:
        return "A"
    if score >= 8.0:
        return "B"
    if score >= 7.0:
        return "C"
    if score >= 5.0:
        return "D"
    return "F"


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

    audit = verify_claims(
        sections,
        sources,
        min_coverage=settings.citation_min_coverage,
        require_source_evidence=settings.require_source_evidence,
        min_overlap=settings.evidence_min_overlap,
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

    claims = audit.get("claims") or []
    unverified_claims = sum(
        1 for claim in claims if claim.get("status") in ("unverified", "uncited")
    )
    # Weighted rubric (max 10 before error penalty). Grounding uses declared
    # provenance coverage plus support among cited claims, so [unverified]
    # disclosures count as declared provenance while unsupported citations hurt.
    grounding_score = 3.0 * citation_coverage + 3.0 * supported_ratio
    section_score = 1.5 if section_count_ok else 0.0
    word_score = 1.0 * float(word_metrics["word_compliance"])
    heading_score = 0.5 if heading_metrics["heading_structure_ok"] else 0.0
    diversity_score = min(1.0, float(source_metrics["unique_domains"]) / 5.0)
    error_penalty = min(0.5, 0.5 * (len(errors) / 5.0))
    rubric_score = round(
        max(1.0, min(10.0, grounding_score + section_score + word_score + heading_score + diversity_score - error_penalty)),
        2,
    )

    criteria: dict[str, bool] = {
        "section_count": section_count_ok,
        "keyword_coverage": keyword_coverage >= (spec.min_keyword_coverage if spec else 0.5),
        "citation_coverage": citation_coverage >= (spec.min_citation_coverage if spec else settings.citation_min_coverage),
        "evidence_coverage": supported_ratio >= (spec.min_evidence_coverage if spec else 0.5),
        "source_count": source_metrics["source_count"] >= (spec.min_source_count if spec else 5),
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
    if not criteria["evidence_coverage"]:
        issues.append(
            f"error: supported claim ratio {supported_ratio:.0%} below benchmark minimum"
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
    }
    rubric = {
        "score": rubric_score,
        "grade": _grade(rubric_score),
        "threshold": rubric_threshold,
        "breakdown": {
            "grounding": round(grounding_score, 2),
            "section_structure": section_score,
            "word_budget": round(word_score, 2),
            "heading_structure": heading_score,
            "source_diversity": round(diversity_score, 2),
            "error_penalty": round(error_penalty, 2),
        },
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
