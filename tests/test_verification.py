"""Hermetic tests for semantic claim-evidence verification and exact quotes."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from report_agent import compile_persist, nodes
from report_agent.citations import verify_claims
from report_agent.config import Settings
from tests.helpers import settings_factory
from report_agent.verification import verify_claims_semantically


class FakeResp:
    def __init__(self, content: str, usage: dict | None = None):
        self.content = content
        self.usage_metadata = usage or {}


SUPPORTED_SOURCES = [
    {
        "id": 1,
        "title": "Quantum source",
        "url": "https://example.com/q",
        "snippet": "",
        "read_state": "retrieved",
        "evidence": (
            "Quantum processors reached 100 qubits in 2025. "
            "Quantum roadmap targets 1000 qubits."
        ),
    }
]



def _settings(**overrides) -> Settings:
    return settings_factory(**{"semantic_verification_enabled": True, **overrides})


def _fake_verifier(response_json: str, usage: dict | None = None):
    fake = MagicMock()
    fake.invoke.return_value = FakeResp(
        response_json,
        usage or {"input_tokens": 40, "output_tokens": 12, "total_tokens": 52},
    )
    return fake


def test_semantic_verification_disabled_preserves_deterministic_audit():
    settings = Settings(db_path="")
    settings.semantic_verification_enabled = False
    sections = [
        {
            "heading": "1. Quantum",
            "body": "Quantum processors reached 100 qubits in 2025 [S1].",
        }
    ]
    audit = verify_claims(sections, SUPPORTED_SOURCES)
    out = verify_claims_semantically(SUPPORTED_SOURCES, audit, settings)
    assert out["audit"]["semantic_verification"]["status"] == "disabled"
    assert out["audit"]["claims"][0]["status"] == "supported"
    assert out["usage"]["total_tokens"] == 0
    assert out["errors"] == []


def test_semantic_verifier_promotes_paraphrase_with_exact_quote():
    settings = _settings(evidence_min_overlap=0.9)
    sections = [
        {
            "heading": "1. Quantum",
            "body": "Quantum processors hit milestone figures in 2025 [S1].",
        }
    ]
    audit = verify_claims(
        sections,
        SUPPORTED_SOURCES,
        min_overlap=settings.evidence_min_overlap,
        min_evidence_coverage=settings.evidence_min_coverage,
    )
    assert audit["claims"][0]["status"] == "unverified"
    fake = _fake_verifier(
        '{"verifications": [{"claim_index": 0, "supported": true, '
        '"quote": "Quantum processors reached 100 qubits in 2025.", '
        '"reason": "same milestone and year"}]}'
    )
    with patch(
        "report_agent.verification.get_llm_with_fallback", return_value=fake
    ):
        out = verify_claims_semantically(SUPPORTED_SOURCES, audit, settings)
    enriched = out["audit"]
    claim = enriched["claims"][0]
    assert claim["status"] == "supported"
    assert claim["semantic_supported"] is True
    assert claim["semantic_source_id"] == 1
    assert claim["semantic_quote"] == "Quantum processors reached 100 qubits in 2025."
    assert any(q.get("verified_by") == "semantic" for q in claim["quotes"])
    assert enriched["metrics"]["evidence_coverage"] == 1.0
    assert enriched["semantic_verification"]["supported"] == 1
    assert enriched["semantic_verification"]["exact_quotes"] == 1
    assert out["usage"]["total_tokens"] == 52
    assert not any("without a verbatim supporting quote" in i for i in enriched["issues"])
    assert out["errors"] == []


def test_semantic_verifier_routes_through_shared_invocation_helpers():
    settings = _settings(evidence_min_overlap=0.9)
    sections = [
        {
            "heading": "1. Quantum",
            "body": "Quantum processors hit milestone figures in 2025 [S1].",
        }
    ]
    audit = verify_claims(
        sections,
        SUPPORTED_SOURCES,
        min_overlap=settings.evidence_min_overlap,
        min_evidence_coverage=settings.evidence_min_coverage,
    )
    fake = _fake_verifier(
        '{"verifications": [{"claim_index": 0, "supported": true, '
        '"quote": "Quantum processors reached 100 qubits in 2025.", '
        '"reason": "same milestone and year"}]}'
    )
    with patch(
        "report_agent.verification.get_llm_with_fallback", return_value=fake
    ) as factory:
        out = verify_claims_semantically(SUPPORTED_SOURCES, audit, settings)
    factory.assert_called_once()
    assert factory.call_args.args[0] == settings
    assert factory.call_args.kwargs == {
        "temperature": 0.0,
        "max_tokens": settings.semantic_max_tokens,
        "node": "semantic_verify",
    }
    fake.invoke.assert_called_once()
    assert out["usage"]["total_tokens"] == 52
    assert out["audit"]["semantic_verification"]["status"] == "llm"
    assert out["errors"] == []


def test_semantic_verifier_rejects_deterministic_false_positive():
    settings = _settings()
    sections = [
        {
            "heading": "1. Quantum",
            "body": "Quantum processors reached 100 qubits in 2025 [S1].",
        }
    ]
    audit = verify_claims(
        sections,
        SUPPORTED_SOURCES,
        min_overlap=settings.evidence_min_overlap,
        min_evidence_coverage=settings.evidence_min_coverage,
    )
    assert audit["claims"][0]["status"] == "supported"
    fake = _fake_verifier(
        '{"verifications": [{"claim_index": 0, "supported": false, '
        '"quote": "", "reason": "claim distorts the milestone"}]}'
    )
    with patch(
        "report_agent.verification.get_llm_with_fallback", return_value=fake
    ):
        out = verify_claims_semantically(SUPPORTED_SOURCES, audit, settings)
    enriched = out["audit"]
    claim = enriched["claims"][0]
    assert claim["status"] == "unverified"
    assert claim["supported"] is False
    assert claim["semantic_supported"] is False
    assert claim["quotes"] == []
    assert enriched["metrics"]["evidence_coverage"] == 0.0
    assert enriched["semantic_verification"]["rejected"] == 1
    assert any("semantic verifier rejected claim" in i for i in enriched["issues"])


def test_semantic_verifier_rejects_non_verbatim_quote():
    settings = _settings()
    sections = [
        {
            "heading": "1. Quantum",
            "body": "Quantum processors reached 100 qubits in 2025 [S1].",
        }
    ]
    audit = verify_claims(
        sections,
        SUPPORTED_SOURCES,
        min_overlap=settings.evidence_min_overlap,
        min_evidence_coverage=settings.evidence_min_coverage,
    )
    fake = _fake_verifier(
        '{"verifications": [{"claim_index": 0, "supported": true, '
        '"quote": "Quantum processors reached around 999 qubits in 2026.", '
        '"reason": "invented quote"}]}'
    )
    with patch(
        "report_agent.verification.get_llm_with_fallback", return_value=fake
    ):
        out = verify_claims_semantically(SUPPORTED_SOURCES, audit, settings)
    enriched = out["audit"]
    claim = enriched["claims"][0]
    assert claim["status"] == "unverified"
    assert claim["supported"] is False
    assert claim["semantic_quote"] == ""
    assert enriched["semantic_verification"]["exact_quotes"] == 0
    assert enriched["semantic_verification"]["invalid"] == 1
    assert any("semantic verifier rejected claim" in i for i in enriched["issues"])


def test_semantic_verifier_failure_falls_back_to_deterministic_audit():
    settings = _settings()
    sections = [
        {
            "heading": "1. Quantum",
            "body": "Quantum processors reached 100 qubits in 2025 [S1].",
        }
    ]
    audit = verify_claims(
        sections,
        SUPPORTED_SOURCES,
        min_overlap=settings.evidence_min_overlap,
        min_evidence_coverage=settings.evidence_min_coverage,
    )
    fake = MagicMock()
    fake.invoke.side_effect = RuntimeError("verifier down")
    with patch(
        "report_agent.verification.get_llm_with_fallback", return_value=fake
    ):
        out = verify_claims_semantically(SUPPORTED_SOURCES, audit, settings)
    enriched = out["audit"]
    assert enriched["semantic_verification"]["status"] == "fallback"
    assert enriched["claims"][0]["status"] == "supported"
    assert enriched["metrics"]["evidence_coverage"] == 1.0
    assert any("semantic claim verification failed" in e for e in out["errors"])


def test_semantic_verifier_invalid_json_falls_back():
    settings = _settings()
    sections = [
        {
            "heading": "1. Quantum",
            "body": "Quantum processors reached 100 qubits in 2025 [S1].",
        }
    ]
    audit = verify_claims(sections, SUPPORTED_SOURCES)
    fake = _fake_verifier("not valid json")
    with patch(
        "report_agent.verification.get_llm_with_fallback", return_value=fake
    ):
        out = verify_claims_semantically(SUPPORTED_SOURCES, audit, settings)
    assert out["audit"]["semantic_verification"]["status"] == "fallback"
    assert any("invalid JSON" in e for e in out["errors"])


def test_compile_node_runs_semantic_verifier_and_records_usage():
    settings = _settings()
    sections = [
        {
            "heading": "1. Quantum",
            "body": "Quantum processors reached 100 qubits in 2025 [S1].",
            "index": 0,
        }
    ]
    fake = _fake_verifier(
        '{"verifications": [{"claim_index": 0, "supported": true, '
        '"quote": "Quantum processors reached 100 qubits in 2025.", '
        '"reason": "entailed"}]}'
    )
    state = {
        "topic": "quantum",
        "outline": {"report_title": "Quantum Report"},
        "sections": sections,
        "sources": SUPPORTED_SOURCES,
        "errors": [],
    }
    with patch(
        "report_agent.verification.get_llm_with_fallback", return_value=fake
    ), patch.object(compile_persist, "render_markdown", return_value="# Report\n"), patch.object(
        compile_persist, "write_report_files", return_value=["out/report.md"]
    ):
        out = nodes.compile_report_node(state, settings)
    assert out["claim_audit"]["semantic_verification"]["status"] == "llm"
    assert out["claim_audit"]["claims"][0]["status"] == "supported"
    assert out["usage"]["total_tokens"] == 52
