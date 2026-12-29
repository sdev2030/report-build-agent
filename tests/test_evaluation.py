"""Hermetic tests for the report quality evaluation harness and benchmarks."""

from __future__ import annotations

import json

from report_agent.config import Settings
from report_agent.evaluation import (
    BENCHMARK_TOPICS,
    BenchmarkTopic,
    evaluate_report_record,
    evaluate_saved_reports,
    main,
    match_benchmark_topic,
    run_benchmark,
)
from report_agent.persistence import ReportStore


def _clean_record(topic: str, spec: BenchmarkTopic | None = None, *, repeats: int = 8) -> dict:
    """Build a fully grounded, structurally clean record for a topic."""
    sentences = [
        f"{topic} milestone reached 100 units in 2025.",
        f"{topic} investment reached 5 billion dollars.",
        f"{topic} roadmap targets 1000 deployments.",
        f"{topic} reliability improved accuracy.",
        f"{topic} platforms expanded access.",
    ]
    evidence_text = " ".join(sentences)
    body = " ".join(f"{s.rstrip('.')} [S1]." for s in sentences * repeats)
    sections = [
        {"heading": "1. Overview", "body": body, "index": 0},
        {"heading": "2. Current state", "body": body, "index": 1},
        {"heading": "3. Outlook", "body": body, "index": 2},
    ]
    sources = [
        {
            "id": i,
            "title": f"Source {i}",
            "url": f"https://src{i}.example.com/{i}",
            "snippet": "",
            "read_state": "retrieved",
            "evidence": evidence_text,
        }
        for i in range(1, 6)
    ]
    return {
        "topic": topic,
        "title": f"Report on {topic}",
        "outline": {"report_title": f"Report on {topic}", "sections": []},
        "sections": sections,
        "sources": sources,
        "errors": [],
        "markdown": f"# Report on {topic}\n",
        "html": "",
        "section_count": len(sections),
        "source_count": len(sources),
        "word_count": sum(len(s["body"].split()) for s in sections),
        "status": "completed",
        "created_at": "2026-01-01T00:00:00",
        "token_usage": {},
    }


def test_match_benchmark_topic():
    assert match_benchmark_topic("The state of quantum computing in 2025").name == "quantum-computing-2025"
    assert match_benchmark_topic("Solid-state battery technology and commercialization").name == "solid-state-batteries"
    assert match_benchmark_topic("Quantum chips explained").name == "quantum-computing-2025"
    assert match_benchmark_topic("medieval history") is None


def test_benchmark_evidence_threshold_matches_pipeline_gate():
    settings = Settings()
    assert settings.evidence_min_coverage == 0.4
    assert all(
        spec.min_evidence_coverage == settings.evidence_min_coverage
        for spec in BENCHMARK_TOPICS
    )


def test_clean_record_scores_high_and_passes_benchmark():
    topic = BENCHMARK_TOPICS[1].topic
    record = _clean_record(topic)
    result = evaluate_report_record(record, Settings())
    metrics = result["metrics"]
    assert metrics["section_count"] == 3
    assert metrics["source_count"] == 5
    assert metrics["retrieved_source_count"] == 5
    assert metrics["evidence_source_count"] == 5
    assert metrics["unique_domains"] == 5
    assert metrics["citation_coverage"] == 1.0
    assert metrics["evidence_coverage"] == 1.0
    assert metrics["supported_cited_ratio"] == 1.0
    assert metrics["unverified_claims"] == 0
    assert metrics["duplicate_headings"] == 0
    assert metrics["word_compliance"] == 1.0
    assert metrics["keyword_coverage"] == 1.0
    assert result["rubric"]["score"] == 10.0
    assert result["rubric"]["grade"] == "A"
    assert result["passed"] is True
    assert result["issues"] == []
    assert result["benchmark"]["name"] == "quantum-computing-2025"
    assert all(result["rubric"]["criteria"].values())


def test_failing_record_reports_metrics_and_issues():
    topic = BENCHMARK_TOPICS[1].topic
    record = {
        "topic": topic,
        "title": "Quantum draft",
        "outline": {},
        "sections": [
            {
                "heading": "1. Overview",
                "body": (
                    "Uncited generic prose about quantum computing without source references. " * 10
                ),
                "index": 0,
            },
            {"heading": "1. Overview", "body": "Uncited second prose about quantum outlook.", "index": 1},
        ],
        "sources": [],
        "errors": ["pipeline diagnostic"],
        "markdown": "",
        "html": "",
        "created_at": "2026-01-01T00:00:00",
    }
    result = evaluate_report_record(record, Settings())
    metrics = result["metrics"]
    assert metrics["section_count"] == 2
    assert metrics["source_count"] == 0
    assert metrics["citation_coverage"] == 0.0
    assert metrics["evidence_coverage"] == 0.0
    assert metrics["duplicate_headings"] == 1
    assert metrics["word_compliance"] == 0.0
    assert metrics["diagnostic_count"] == 1
    assert result["rubric"]["score"] < 7.0
    assert result["passed"] is False
    assert result["benchmark"]["name"] == "quantum-computing-2025"
    assert any("duplicate heading" in issue for issue in result["issues"])
    assert any("section count 2 outside expected" in issue for issue in result["issues"])
    assert any("word budget compliance" in issue for issue in result["issues"])
    assert any("source count 0 below benchmark minimum" in issue for issue in result["issues"])
    assert any("citation coverage 0% below threshold" in issue for issue in result["issues"])


def test_topic_keyword_coverage_is_a_criterion():
    topic = BENCHMARK_TOPICS[0].topic
    record = _clean_record(topic)
    result = evaluate_report_record(record, Settings())
    assert result["metrics"]["keyword_coverage"] == 1.0
    assert result["rubric"]["criteria"]["keyword_coverage"] is True

    off_topic = dict(record)
    off_topic["title"] = "Unrelated title"
    off_topic["sections"] = [
        {"heading": "1. Overview", "body": "Quantum processors reached 100 qubits in 2025 [S1].", "index": 0},
        {"heading": "2. Current state", "body": "Quantum processors reached 100 qubits in 2025 [S1].", "index": 1},
        {"heading": "3. Outlook", "body": "Quantum processors reached 100 qubits in 2025 [S1].", "index": 2},
    ]
    result2 = evaluate_report_record(off_topic, Settings(), BENCHMARK_TOPICS[0])
    assert result2["metrics"]["keyword_coverage"] < 0.5
    assert result2["rubric"]["criteria"]["keyword_coverage"] is False
    assert result2["passed"] is False
    assert any("topic keyword coverage" in issue for issue in result2["issues"])


def test_evaluator_score_footer_is_parsed():
    record = _clean_record(BENCHMARK_TOPICS[1].topic)
    record["markdown"] = "# Report\n*Quality evaluation: 8.25/10 (target >= 7.00; revision rounds: 1)*\n"
    result = evaluate_report_record(record, Settings())
    assert result["metrics"]["evaluator_score"] == 8.25


def test_persisted_evaluation_and_audit_drive_unified_rubric():
    topic = BENCHMARK_TOPICS[1].topic
    record = _clean_record(topic)
    record["markdown"] = (
        "# Report\n"
        "*Quality evaluation: 8.50/10 (target >= 7.00; revision rounds: 0; "
        "unified rubric 8.50/10 B)*\n"
    )
    record["claim_audit"] = {
        "metrics": {
            "prose_sentences": 120,
            "cited_sentences": 120,
            "declared_sentences": 120,
            "supported_sentences": 120,
            "uncited_sentences": 0,
            "citation_coverage": 1.0,
            "evidence_coverage": 1.0,
            "supported_cited_ratio": 1.0,
            "orphan_citations": 0,
        },
        "claims": [
            {
                "section": "1. Overview",
                "claim": "supported claim",
                "source_ids": [1],
                "supported": True,
                "status": "supported",
                "quotes": [{"source_id": 1, "quote": "quote"}],
            }
        ],
        "issues": [],
    }
    record["report_evaluation"] = {
        "enabled": True,
        "status": "llm",
        "score": 8.5,
        "deterministic_score": 8.5,
        "llm_score": 4.0,
        "llm_advisory_score": 4.0,
        "rubric": {
            "score": 8.5,
            "grade": "B",
            "breakdown": {"grounding": 7.0},
        },
    }
    result = evaluate_report_record(record, Settings(), BENCHMARK_TOPICS[1])
    assert result["rubric"]["score"] == 10.0
    assert result["rubric"]["grade"] == "A"
    assert result["rubric"]["source"] == "recomputed"
    assert result["metrics"]["stored_evaluation_score"] == 8.5
    assert result["metrics"]["stored_llm_score"] == 4.0
    assert result["metrics"]["evaluator_score"] == 8.5
    assert result["metrics"]["evidence_coverage"] == 1.0
    assert result["passed"] is True


def test_harness_recomputes_rubric_with_final_diagnostics():
    topic = BENCHMARK_TOPICS[1].topic
    base_record = _clean_record(topic)
    base_record["sections"][0]["body"] = " ".join(
        ["Uncited quantum outlook sentence."] * 120
    )
    base_result = evaluate_report_record(base_record, Settings(), BENCHMARK_TOPICS[1])
    base_score = base_result["rubric"]["score"]

    record = dict(base_record)
    record["errors"] = ["compile diagnostic"]
    record["report_evaluation"] = {
        "enabled": True,
        "score": base_score,
        "rubric": {"score": base_score, "grade": "B"},
    }
    result = evaluate_report_record(record, Settings(), BENCHMARK_TOPICS[1])
    assert result["rubric"]["source"] == "recomputed"
    assert result["rubric"]["score"] == round(base_score - 0.1, 2)
    assert result["rubric"]["breakdown"]["error_penalty"] == 0.1
    assert result["metrics"]["stored_evaluation_score"] == base_score


def test_summary_prose_is_audited_when_audit_is_recomputed():
    topic = BENCHMARK_TOPICS[1].topic
    record = _clean_record(topic)
    record["markdown"] = (
        "# Report on quantum computing\n\n"
        "## Executive Summary\n\n"
        "Uncited executive claim about quantum computing outlook.\n\n"
        "## Table of Contents\n\n"
        "- [1. Overview](#1-overview)\n"
    )
    result = evaluate_report_record(record, Settings(), BENCHMARK_TOPICS[1])
    metrics = result["metrics"]
    assert metrics["prose_sentences"] == 121
    assert metrics["unverified_claims"] == 1
    assert any(
        "Executive Summary" in issue
        and ("uncited" in issue or "no [S#] citations" in issue)
        for issue in result["issues"]
    )


def test_golden_regression_unverified_heavy_report_fails_evidence_gate():
    topic = BENCHMARK_TOPICS[1].topic
    record = _clean_record(topic)
    sentence = f"{topic} outlook assessment remains unverified [unverified]."
    body = " ".join([sentence] * 40)
    record["sections"] = [
        {"heading": "1. Overview", "body": body, "index": 0},
        {"heading": "2. Current state", "body": body, "index": 1},
        {"heading": "3. Outlook", "body": body, "index": 2},
    ]
    result = evaluate_report_record(record, Settings(), BENCHMARK_TOPICS[1])
    metrics = result["metrics"]
    assert metrics["citation_coverage"] == 1.0
    assert metrics["evidence_coverage"] == 0.0
    assert metrics["supported_cited_ratio"] == 0.0
    assert metrics["unverified_claims"] > 0
    assert result["rubric"]["criteria"]["evidence_coverage"] is False
    assert result["rubric"]["criteria"]["supported_cited_ratio"] is False
    assert result["passed"] is False
    assert any("evidence coverage 0% below benchmark minimum" in i for i in result["issues"])


def test_golden_regression_low_retrieval_source_count_and_diversity_fail():
    topic = BENCHMARK_TOPICS[1].topic
    record = _clean_record(topic)
    record["sources"] = record["sources"][:2]
    result = evaluate_report_record(record, Settings(), BENCHMARK_TOPICS[1])
    metrics = result["metrics"]
    assert metrics["retrieved_source_count"] == 2
    assert metrics["unique_domains"] == 2
    criteria = result["rubric"]["criteria"]
    assert criteria["retrieved_source_count"] is False
    assert criteria["source_diversity"] is False
    assert result["passed"] is False
    assert any("retrieved source count 2 below benchmark minimum" in i for i in result["issues"])
    assert any("unique source domains 2 below benchmark minimum" in i for i in result["issues"])


def test_evaluate_saved_reports_and_run_benchmark(tmp_path):
    db_path = tmp_path / "eval.db"
    store = ReportStore(db_path)
    for spec in BENCHMARK_TOPICS:
        store.save_report(_clean_record(spec.topic))
    store.close()

    evaluated = evaluate_saved_reports(db_path, Settings())
    assert evaluated["summary"]["report_count"] == 2
    assert evaluated["summary"]["passed_count"] == 2
    assert evaluated["summary"]["failed_count"] == 0
    assert evaluated["summary"]["mean_rubric_score"] == 10.0
    assert len(evaluated["evaluations"]) == 2
    names = {ev["benchmark"]["name"] for ev in evaluated["evaluations"]}
    assert names == {spec.name for spec in BENCHMARK_TOPICS}

    benchmark = run_benchmark(db_path, Settings())
    assert benchmark["benchmark"]["passed"] is True
    assert benchmark["benchmark"]["failed_topics"] == []
    assert benchmark["benchmark"]["missing_topics"] == []
    assert [t["status"] for t in benchmark["benchmark"]["topics"]] == ["passed", "passed"]


def test_run_benchmark_reports_missing_and_failed_topics(tmp_path):
    db_path = tmp_path / "partial.db"
    store = ReportStore(db_path)
    store.save_report(_clean_record(BENCHMARK_TOPICS[1].topic))
    store.close()
    benchmark = run_benchmark(db_path, Settings())
    assert benchmark["benchmark"]["passed"] is False
    assert benchmark["benchmark"]["passed_topics"] == ["quantum-computing-2025"]
    assert benchmark["benchmark"]["missing_topics"] == ["solid-state-batteries"]
    assert benchmark["benchmark"]["failed_topics"] == []


def test_cli_main_success_and_failure_exit_codes(tmp_path, capsys):
    db_path = tmp_path / "cli.db"
    store = ReportStore(db_path)
    for spec in BENCHMARK_TOPICS:
        store.save_report(_clean_record(spec.topic))
    store.close()

    code = main(["--db", str(db_path), "--compact"])
    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert code == 0
    assert parsed["benchmark"]["passed"] is True
    assert parsed["summary"]["report_count"] == 2

    empty_db = tmp_path / "empty.db"
    ReportStore(empty_db).close()
    code2 = main(["--db", str(empty_db)])
    parsed2 = json.loads(capsys.readouterr().out)
    assert code2 == 1
    assert parsed2["benchmark"]["passed"] is False
    assert len(parsed2["benchmark"]["missing_topics"]) == 2
