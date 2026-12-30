"""Hermetic tests for claim-level evidence verification and source ledger."""

from __future__ import annotations

from functools import partial
from typing import cast
from unittest.mock import patch

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from report_agent import compile_persist, nodes
from report_agent.citations import (
    SourceRegistry,
    canonicalize_url,
    find_supporting_quote,
    select_evidence_quotes,
    verify_claims,
)
from report_agent.config import Settings
from report_agent.persistence import ReportStore
from report_agent.state import ReportState
from report_agent.tools import research as tools


class FakeResponse:
    def __init__(self, status_code=200, headers=None, chunks=None, encoding="utf-8"):
        self.status_code = status_code
        self.headers = headers or {}
        self._chunks = chunks or []
        self.encoding = encoding
        self.closed = False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=8192):
        for chunk in self._chunks:
            yield chunk

    def close(self):
        self.closed = True


def _public_dns(monkeypatch):
    def fake_getaddrinfo(host, port, **kwargs):
        return [(2, 1, 0, "", ("93.184.216.34", port))]

    monkeypatch.setattr(tools.socket, "getaddrinfo", fake_getaddrinfo)


def test_canonicalize_url_and_registry_evidence_upgrade():
    assert canonicalize_url("HTTPS://Example.COM/a/?utm_source=x#frag") == "https://example.com/a"
    reg = SourceRegistry()
    sid = reg.register("Page", "https://example.com/a/", "search snippet")
    assert sid == 1
    fetched = reg.record_fetch(
        "https://example.com/a?utm_campaign=y",
        "Quantum chips reached 100 qubits in 2025. Other sentence.",
        read_state="retrieved",
    )
    assert fetched == sid
    item = reg.items()[0]
    assert item["read_state"] == "retrieved"
    assert "Quantum chips reached 100 qubits in 2025" in item["evidence"]
    assert reg.register("Duplicate", "https://example.com/a#other", "ignored") == sid
    assert len(reg.items()) == 1


def test_registry_from_items_preserves_ids_and_adds_new_sources():
    reg = SourceRegistry.from_items(
        [
            {"id": 3, "title": "Three", "url": "https://three.example/x", "snippet": "s"},
            {"id": 7, "title": "Seven", "url": "https://seven.example/y", "read_state": "retrieved", "evidence": "evidence"},
        ]
    )
    assert [i["id"] for i in reg.items()] == [3, 7]
    new_id = reg.register("New", "https://new.example/z", "snippet")
    assert new_id == 8
    assert reg.items()[-1]["id"] == 8


def test_find_supporting_quote_requires_token_overlap_and_numbers():
    evidence = (
        "Quantum processors reached 100 qubits in 2025. "
        "Solid-state batteries use ceramic electrolytes."
    )
    quote = find_supporting_quote(
        "Quantum processors reached 100 qubits in 2025 [S1].",
        evidence,
        min_overlap=0.45,
    )
    assert quote == "Quantum processors reached 100 qubits in 2025."
    # Claim with a mismatched number should not get the quote.
    bad = find_supporting_quote(
        "Quantum processors reached 999 qubits in 2025 [S1].", evidence
    )
    assert bad is None


def test_select_evidence_quotes_handles_long_section_keyword_sets():
    keywords = " ".join(
        [
            "Quantum computing",
            "qubits",
            "NISQ era",
            "fault-tolerant application-scale quantum",
            "error correction",
            "surface codes",
            "physical qubits",
            "logical qubits",
            "real-time syndrome decoding",
            "exponential speedups",
            "encryption",
            "physics chemistry simulation",
            "quantum technology monitor 2025",
            "commercial milestones",
            "investment",
            "hardware roadmaps",
            "hybrid classical quantum",
            "quantum advantage",
            "benchmark utility",
            "security migration",
        ]
        * 5
    )
    evidence = (
        "Quantum processors reached 100 qubits in 2025. "
        "Quantum roadmap targets fault-tolerant logical qubits with error correction."
    )
    quotes = select_evidence_quotes(evidence, keywords, limit=2, min_overlap=0.15)
    assert quotes
    assert quotes[0].startswith("Quantum roadmap targets fault-tolerant logical qubits")


def test_select_evidence_quotes_rejects_irrelevant_sentences_when_keywords_small():
    quotes = select_evidence_quotes(
        "Quantum processors reached 100 qubits in 2025. "
        "Baking sourdough bread requires a sturdy starter culture.",
        "quantum processors qubits",
        limit=2,
        min_overlap=0.15,
    )
    assert quotes == ["Quantum processors reached 100 qubits in 2025."]


def test_verify_claims_clean_supported_report():
    sections = [
        {
            "heading": "1. Quantum",
            "body": "Quantum processors reached 100 qubits in 2025 [S1].",
        }
    ]
    sources = [
        {
            "id": 1,
            "title": "Quantum source",
            "url": "https://example.com/q",
            "snippet": "snippet",
            "read_state": "retrieved",
            "evidence": "Quantum processors reached 100 qubits in 2025.",
        }
    ]
    audit = verify_claims(sections, sources, min_coverage=0.6)
    assert audit["issues"] == []
    assert audit["metrics"]["citation_coverage"] == 1.0
    assert audit["metrics"]["supported_sentences"] == 1
    assert audit["claims"][0]["status"] == "supported"
    assert audit["claims"][0]["quotes"][0]["quote"] == "Quantum processors reached 100 qubits in 2025."


def test_verify_claims_flags_source_without_fetched_evidence():
    sections = [
        {"heading": "1. A", "body": "Quantum processors reached 100 qubits [S1]."}
    ]
    sources = [
        {
            "id": 1,
            "title": "Snippet only",
            "url": "https://example.com/q",
            "snippet": "Quantum processors reached 100 qubits.",
            "read_state": "discovered",
            "evidence": "",
        }
    ]
    audit = verify_claims(sections, sources, require_source_evidence=True)
    assert any("without retrieved evidence" in issue for issue in audit["issues"])
    assert audit["metrics"]["supported_sentences"] == 0


def test_verify_claims_flags_claim_without_supporting_quote():
    sections = [
        {"heading": "1. A", "body": "Quantum processors reached 100 qubits [S1]."}
    ]
    sources = [
        {
            "id": 1,
            "title": "Unrelated page",
            "url": "https://example.com/q",
            "snippet": "",
            "read_state": "retrieved",
            "evidence": "Ceramic electrolytes improve battery safety.",
        }
    ]
    audit = verify_claims(sections, sources, require_source_evidence=True)
    assert any("without a verbatim supporting quote" in issue for issue in audit["issues"])
    assert audit["claims"][0]["status"] == "unverified"


def test_unverified_markers_count_as_declared_provenance():
    sections = [
        {
            "heading": "1. Quantum",
            "body": (
                "Quantum processors reached 100 qubits in 2025 [S1]. "
                "General outlook claim from internal knowledge [unverified]."
            ),
        }
    ]
    sources = [
        {
            "id": 1,
            "title": "Quantum source",
            "url": "https://example.com/q",
            "snippet": "",
            "read_state": "retrieved",
            "evidence": "Quantum processors reached 100 qubits in 2025.",
        }
    ]
    audit = verify_claims(sections, sources, min_coverage=0.9)
    metrics = audit["metrics"]
    assert metrics["prose_sentences"] == 2
    assert metrics["cited_sentences"] == 1
    assert metrics["declared_sentences"] == 2
    assert metrics["citation_coverage"] == 1.0
    assert metrics["uncited_sentences"] == 0
    assert metrics["evidence_coverage"] == 0.5
    assert audit["claims"][1]["status"] == "unverified"
    assert audit["issues"] == []


def test_find_supporting_quote_matches_paraphrase_with_stems_and_year_context():
    evidence = (
        "Is Nvidia's Jensen Huang Right? Huang predicted it will be 15 to 30 years "
        "before the technology is commercially viable. CES 2025 keynote coverage."
    )
    claim = (
        "Jensen Huang predicted January 2025 quantum computing would be 15 to 30 "
        "years from commercial viability [S1]."
    )
    quote = find_supporting_quote(claim, evidence, min_overlap=0.35)
    assert quote == (
        "Huang predicted it will be 15 to 30 years before the technology is "
        "commercially viable."
    )
    # A figure absent from the whole evidence text is still rejected.
    invented = claim.replace("15 to 30", "999")
    assert find_supporting_quote(invented, evidence, min_overlap=0.35) is None


def test_verify_claims_evidence_coverage_gate():
    sections = [
        {
            "heading": "1. A",
            "body": (
                "Quantum processors reached 100 qubits in 2025 [S1]. "
                "Uncited general outlook prose about quantum trends."
            ),
        }
    ]
    sources = [
        {
            "id": 1,
            "title": "Quantum source",
            "url": "https://example.com/q",
            "snippet": "",
            "read_state": "retrieved",
            "evidence": "Quantum processors reached 100 qubits in 2025.",
        }
    ]
    audit = verify_claims(
        sections,
        sources,
        min_coverage=0.0,
        min_evidence_coverage=0.6,
    )
    assert audit["metrics"]["evidence_coverage"] == 0.5
    assert any(
        "evidence coverage 50% below threshold 60%" in issue
        for issue in audit["issues"]
    )


def test_evidence_sentence_extraction_flattens_lines_and_filters_boilerplate():
    evidence = (
        "Skip to content. Quantum processors reached\n100 qubits in 2025. Subscribe."
    )
    quote = find_supporting_quote(
        "Quantum processors reached 100 qubits in 2025 [S1].",
        evidence,
        min_overlap=0.35,
    )
    assert quote == "Quantum processors reached 100 qubits in 2025."
    assert find_supporting_quote("Skip to content.", evidence) is None


def test_html_to_text_prefers_article_or_main_content():
    html = (
        "<html><body>"
        "<header>Site Menu</header>"
        "<main><p>Quantum processors reached 100 qubits in 2025.</p></main>"
        "<footer>Footer boilerplate text</footer>"
        "</body></html>"
    )
    text = tools.html_to_text(html)
    assert "Quantum processors reached 100 qubits in 2025." in text
    assert "Site Menu" not in text
    assert "Footer boilerplate text" not in text


def test_verify_claims_coverage_gate():
    sections = [
        {
            "heading": "1. A",
            "body": (
                "Quantum processors reached 100 qubits in 2025 [S1]. "
                "This paragraph contains unrelated uncited prose for coverage."
            ),
        }
    ]
    sources = [
        {
            "id": 1,
            "title": "Quantum source",
            "url": "https://example.com/q",
            "snippet": "",
            "read_state": "retrieved",
            "evidence": "Quantum processors reached 100 qubits in 2025.",
        }
    ]
    audit = verify_claims(sections, sources, min_coverage=0.6)
    assert audit["metrics"]["citation_coverage"] == 0.5
    assert any("citation coverage 50% below threshold 60%" in issue for issue in audit["issues"])


def test_verify_claims_flags_orphans_and_missing_citations():
    sections = [
        {"heading": "A", "body": "Quantum processors reached 100 qubits [S99]. "},
        {"heading": "B", "body": "This section has no citations at all."},
    ]
    audit = verify_claims(sections, [], min_coverage=0.0)
    assert audit["metrics"]["orphan_citations"] == 1
    assert any("[S99]" in issue and "does not exist" in issue for issue in audit["issues"])
    assert any("no [S#] citations" in issue for issue in audit["issues"])


def test_compile_report_node_appends_claim_audit_errors():
    settings = Settings()
    settings.db_path = ""
    state = {
        "topic": "T",
        "outline": {"report_title": "Title"},
        "sections": [
            {"heading": "1. A", "body": "Quantum processors reached 100 qubits [S1].", "index": 0}
        ],
        "sources": [
            {"id": 1, "title": "Snippet", "url": "https://x", "snippet": "Quantum processors reached 100 qubits.", "read_state": "discovered", "evidence": ""}
        ],
        "errors": [],
    }
    with patch.object(compile_persist, "render_markdown", return_value="# Title\n"), patch.object(
        compile_persist, "write_report_files", return_value=["out/report.md"]
    ):
        out = nodes.compile_report_node(state, settings)
    assert out["claim_audit"]["metrics"]["prose_sentences"] == 1
    assert any("without retrieved evidence" in e for e in out["errors"])
    assert state["errors"] == []


def test_compile_diagnostics_reach_graph_checkpoint_and_persistence(tmp_path):
    settings = Settings()
    settings.db_path = str(tmp_path / "reports.db")
    settings.claim_audit_enabled = True
    settings.semantic_verification_enabled = False
    graph = StateGraph(ReportState)
    graph.add_node(
        "compile_report", partial(nodes.compile_report_node, settings=settings)
    )
    graph.add_node(
        "persist_report", partial(nodes.persist_report_node, settings=settings)
    )
    graph.add_edge(START, "compile_report")
    graph.add_edge("compile_report", "persist_report")
    graph.add_edge("persist_report", END)
    compiled = graph.compile(checkpointer=MemorySaver())
    cfg: RunnableConfig = {"configurable": {"thread_id": "compile-diagnostics-test"}}
    initial = cast(
        ReportState,
        {
            "topic": "probe topic",
            "outline": {"report_title": "Probe Report"},
            "errors": ["prior-diagnostic"],
            "sections": [
                {
                    "heading": "S1",
                    "body": "An uncited sentence about widgets.",
                    "index": 0,
                }
            ],
            "summary": "",
            "sources": [],
            "output_paths": [],
            "report_evaluation": {
                "score": 7.0,
                "needs_revision": True,
                "revise_sections": [0],
                "revision_rounds": 0,
            },
        },
    )
    with patch.object(
        compile_persist, "render_markdown", return_value="# Probe report\n"
    ), patch.object(
        compile_persist, "write_report_files", return_value=["out/probe.md"]
    ):
        out = compiled.invoke(initial, cfg)

    checkpoint_errors = compiled.get_state(cfg).values.get("errors") or []
    assert checkpoint_errors == out["errors"]
    assert len(checkpoint_errors) == 2
    assert any("claim audit:" in err for err in checkpoint_errors)
    checkpoint_evaluation = (
        compiled.get_state(cfg).values.get("report_evaluation") or {}
    )
    assert checkpoint_evaluation["diagnostic_count"] == len(checkpoint_errors)

    store = ReportStore(settings.db_path)
    try:
        row = store.get_report(out["report_id"])
    finally:
        store.close()
    assert row is not None
    assert row["errors"] == checkpoint_errors
    assert row["status"] == "degraded"


def test_web_fetch_records_evidence_in_registry(monkeypatch):
    _public_dns(monkeypatch)
    body = b"<html><body><p>" + b"Quantum processors reached 100 qubits in 2025. " * 10 + b"</p></body></html>"
    resp = FakeResponse(200, {"content-type": "text/html"}, chunks=[body])
    monkeypatch.setattr(tools, "_request_get", lambda url, **kwargs: resp)
    s = Settings()
    s.db_path = ""
    reg = SourceRegistry()
    reg.register("Quantum Page", "https://example.com/page", "snippet")
    out = tools._web_fetch("https://example.com/page", s, reg)
    assert "Quantum processors reached 100 qubits" in out
    item = reg.items()[0]
    assert item["read_state"] == "retrieved"
    assert "Quantum processors reached 100 qubits in 2025." in item["evidence"]


def test_web_fetch_failure_records_unavailable(monkeypatch):
    def fake_getaddrinfo(host, port, **kwargs):
        return [(2, 1, 0, "", ("127.0.0.1", port))]

    monkeypatch.setattr(tools.socket, "getaddrinfo", fake_getaddrinfo)
    s = Settings()
    s.db_path = ""
    reg = SourceRegistry()
    reg.register("Blocked", "http://localhost:8888/v1/models", "snippet")
    out = tools._web_fetch("http://localhost:8888/v1/models", s, reg)
    assert "web_fetch failed" in out
    assert reg.items()[0]["read_state"] == "unavailable"
