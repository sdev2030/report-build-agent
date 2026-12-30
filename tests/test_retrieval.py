"""Hermetic tests for query decomposition, section retrieval, and packets."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from langchain_core.messages import HumanMessage

from report_agent import nodes, retrieval_drafting
from tests.helpers import settings_factory as _settings
from report_agent.graph import build_report_graph, route_after_outline
from report_agent.nodes import fallback_outline, normalize_outline


class FakeResp:
    def __init__(self, content: str, usage: dict | None = None):
        self.content = content
        self.usage_metadata = usage or {}



QUANTUM_SECTION = {
    "heading": "1. Quantum processors",
    "objective": "Explain quantum processor qubit milestones.",
    "key_points": ["quantum processors reached 100 qubits", "quantum roadmap"],
    "queries": ["quantum processors qubits 2025", "quantum hardware roadmap"],
}
BATTERY_SECTION = {
    "heading": "2. Solid-state batteries",
    "objective": "Explain ceramic electrolyte batteries.",
    "key_points": ["ceramic electrolytes improve battery safety"],
    "queries": ["solid-state battery ceramic electrolyte safety"],
}


def test_outline_queries_validated_and_fallback_has_queries():
    s = _settings()
    raw = {
        "report_title": "T",
        "sections": [
            {
                "heading": "1. A",
                "objective": "o",
                "key_points": ["p"],
                "queries": ["q one", "q ONE", "", "q two"],
            }
        ],
    }
    out = normalize_outline(raw, "topic", s)
    assert out["sections"][0]["queries"] == ["q one", "q two"]
    fallback = fallback_outline("quantum computing", 4)
    assert len(fallback["sections"]) == 4
    assert all(spec.get("queries") for spec in fallback["sections"])
    assert fallback["sections"][0]["queries"][0].lower().startswith("quantum computing")


def test_build_section_packets_selects_relevant_sources_and_quotes():
    sources = [
        {
            "id": 1,
            "title": "Quantum hardware report",
            "url": "https://example.com/quantum",
            "snippet": "quantum processors",
            "read_state": "retrieved",
            "evidence": "Quantum processors reached 100 qubits in 2025. Quantum roadmap targets 1000 qubits.",
        },
        {
            "id": 2,
            "title": "Battery electrolytes",
            "url": "https://example.com/battery",
            "snippet": "ceramic electrolytes battery safety",
            "read_state": "retrieved",
            "evidence": "Ceramic electrolytes improve battery safety. Solid-state batteries avoid liquid electrolytes.",
        },
        {
            "id": 3,
            "title": "Unrelated page",
            "url": "https://example.com/unrelated",
            "snippet": "gardening tips",
            "read_state": "discovered",
            "evidence": "",
        },
    ]
    outline = {"sections": [QUANTUM_SECTION, BATTERY_SECTION]}
    brief = (
        "## Key facts\n"
        "- Quantum processors reached 100 qubits in 2025 [S1].\n"
        "- Ceramic electrolytes improve battery safety [S2].\n"
        "- Gardening is unrelated.\n"
    )
    packets = nodes.build_section_packets(
        outline["sections"], brief, sources, budget=2500, source_limit=3
    )
    assert len(packets) == 2
    q = packets["0"]
    b = packets["1"]
    assert "[S1]" in q and "Quantum processors reached 100 qubits in 2025." in q
    assert "[S2]" not in q and "Ceramic electrolytes improve battery safety." not in q
    assert "[S2]" in b and "Ceramic electrolytes improve battery safety." in b
    assert "[S1]" not in b and "Quantum processors reached 100 qubits in 2025." not in b
    assert "Quantum processors reached 100 qubits" in q
    assert "Ceramic electrolytes improve battery safety" in b
    assert "[S3]" not in q and "[S3]" not in b
    assert len(q) <= 2500 and len(b) <= 2500


def test_build_section_packets_attaches_multiple_relevant_quotes():
    sources = [
        {
            "id": 1,
            "title": "Quantum evidence page",
            "url": "https://example.com/q1",
            "snippet": "",
            "read_state": "retrieved",
            "evidence": (
                "Quantum processors reached 100 qubits in 2025. "
                "Quantum roadmap targets 1000 qubits. "
                "Quantum processors roadmap adds 2025 products."
            ),
        }
    ]
    packet = nodes.build_section_packets(
        [QUANTUM_SECTION],
        "",
        sources,
        budget=2500,
        source_limit=1,
        quotes_per_source=3,
    )["0"]
    assert packet.count("Quote:") == 3
    assert "Quantum roadmap targets 1000 qubits." in packet


def test_packet_ranking_prefers_authoritative_fresh_sources_and_dedupes():
    authoritative = {
        "id": 1,
        "title": "Quantum processors roadmap arXiv",
        "url": "https://arxiv.org/abs/quantum-2025",
        "snippet": "quantum processors roadmap qubits",
        "read_state": "retrieved",
        "evidence": (
            "Quantum processors reached 100 qubits in 2025. "
            "Quantum roadmap targets 1000 qubits."
        ),
    }
    blog = {
        "id": 2,
        "title": "Quantum processors roadmap blog",
        "url": "https://blog.example.com/quantum",
        "snippet": "quantum processors roadmap qubits",
        "read_state": "retrieved",
        "evidence": "Quantum processors roadmap qubits processors updates.",
    }
    packet = nodes.build_section_packets(
        [QUANTUM_SECTION],
        "",
        [blog, authoritative],
        budget=3000,
        source_limit=2,
        quotes_per_source=2,
    )["0"]
    assert "[S1]" in packet and "[S2]" in packet
    assert packet.index("[S1]") < packet.index("[S2]")

    fresh = {
        "id": 3,
        "title": "Quantum processors roadmap 2025",
        "url": "https://example.com/new",
        "snippet": "",
        "read_state": "retrieved",
        "evidence": "Quantum processors roadmap targets 1000 qubits in 2025.",
    }
    stale = {
        "id": 4,
        "title": "Quantum processors roadmap archive",
        "url": "https://example.com/old",
        "snippet": "",
        "read_state": "retrieved",
        "evidence": "Quantum processors roadmap targets 990 qubits in 2015.",
    }
    packet_fresh = nodes.build_section_packets(
        [QUANTUM_SECTION],
        "",
        [stale, fresh],
        budget=3000,
        source_limit=2,
        quotes_per_source=1,
    )["0"]
    assert packet_fresh.index("[S3]") < packet_fresh.index("[S4]")

    duplicate_evidence = "Quantum processors reached 100 qubits in 2025."
    dup_a = {
        "id": 5,
        "title": "Quantum processors mirror A",
        "url": "https://arxiv.org/abs/a",
        "snippet": "",
        "read_state": "retrieved",
        "evidence": duplicate_evidence,
    }
    dup_b = {
        "id": 6,
        "title": "Quantum processors mirror B",
        "url": "https://blog.example.com/b",
        "snippet": "",
        "read_state": "retrieved",
        "evidence": duplicate_evidence,
    }
    packet_dedupe = nodes.build_section_packets(
        [QUANTUM_SECTION],
        "",
        [dup_b, dup_a],
        budget=3000,
        source_limit=3,
        quotes_per_source=2,
    )["0"]
    assert "[S5]" in packet_dedupe
    assert "[S6]" not in packet_dedupe
    assert packet_dedupe.count("Quote:") == 1


def test_build_section_packets_respects_budget_and_snippet_fallback():
    sources = [
        {
            "id": 4,
            "title": "Snippet only quantum page",
            "url": "https://example.com/q2",
            "snippet": "Quantum processors reached 100 qubits in 2025.",
            "read_state": "discovered",
            "evidence": "",
        }
    ]
    packets = nodes.build_section_packets(
        [QUANTUM_SECTION], "", sources, budget=300, source_limit=1
    )
    packet = packets["0"]
    assert len(packet) <= 300
    assert "## Section Evidence Packet: 1. Quantum processors" in packet


def test_retrieve_evidence_disabled_builds_packets_without_web_calls(monkeypatch):
    calls = {"search": [], "fetch": []}
    monkeypatch.setattr(
        retrieval_drafting, "search_web_query", lambda q, s, r: calls["search"].append(q)
    )
    monkeypatch.setattr(
        retrieval_drafting, "fetch_web_page", lambda u, s, r: calls["fetch"].append(u)
    )
    settings = _settings(section_retrieval_enabled=False, section_packet_char_budget=1200)
    sources = [
        {
            "id": 1,
            "title": "Quantum source",
            "url": "https://example.com/q",
            "snippet": "Quantum processors reached 100 qubits.",
            "read_state": "retrieved",
            "evidence": "Quantum processors reached 100 qubits in 2025.",
        }
    ]
    out = nodes.retrieve_evidence_node(
        {
            "topic": "quantum processors",
            "research_brief": "- Quantum processors reached 100 qubits in 2025 [S1].",
            "outline": {"sections": [QUANTUM_SECTION]},
            "sources": sources,
        },
        settings,
    )
    assert calls == {"search": [], "fetch": []}
    assert out["sources"] == sources
    assert "Quantum processors reached 100 qubits in 2025." in out["section_packets"]["0"]
    assert out["errors"] == []


def test_retrieve_evidence_searches_queries_and_fetches_top_new_source(monkeypatch):
    calls = {"search": [], "fetch": []}

    def fake_search(query, settings, registry):
        calls["search"].append(query)
        registry.register(
            "Quantum Source",
            f"https://example.com/q{len(calls['search'])}",
            "Quantum processors reached 100 qubits.",
        )
        return "search results"

    def fake_fetch(url, settings, registry):
        calls["fetch"].append(url)
        registry.record_fetch(
            url,
            "Quantum processors reached 100 qubits in 2025. Quantum roadmap targets 1000 qubits.",
            read_state="retrieved",
        )
        return "page text"

    monkeypatch.setattr(retrieval_drafting, "search_web_query", fake_search)
    monkeypatch.setattr(retrieval_drafting, "fetch_web_page", fake_fetch)

    settings = _settings(
        section_retrieval_enabled=True,
        section_retrieval_queries=2,
        section_retrieval_fetch_top=1,
        section_packet_char_budget=1500,
        section_packet_source_limit=3,
    )
    out = nodes.retrieve_evidence_node(
        {
            "topic": "quantum processors",
            "research_brief": "- Quantum processors reached 100 qubits in 2025 [S1].",
            "outline": {"sections": [QUANTUM_SECTION]},
            "sources": [],
        },
        settings,
    )
    assert calls["search"] == QUANTUM_SECTION["queries"]
    assert len(calls["fetch"]) == 1
    assert calls["fetch"][0] == "https://example.com/q1"
    items = out["sources"]
    assert items[0]["read_state"] == "retrieved"
    assert "Quantum processors reached 100 qubits in 2025." in items[0]["evidence"]
    packet = out["section_packets"]["0"]
    assert "[S1]" in packet
    assert "Quantum processors reached 100 qubits in 2025." in packet
    assert out["errors"] == []


def test_retrieve_evidence_runs_sections_in_parallel_with_trace(monkeypatch):
    calls = {"search": [], "fetch": []}

    def fake_search(query, settings, registry):
        calls["search"].append(query)
        slug = query.split()[0].lower().strip(",")
        url = f"https://example.com/{slug}/page"
        registry.register(
            f"{slug} source",
            url,
            "Quantum processors reached 100 qubits in 2025."
            if slug == "quantum"
            else "Ceramic electrolytes improve battery safety.",
        )
        return (
            "Web search results:\n\n"
            f"[S1] {slug} source\nURL: {url}\n"
            "Relevant evidence snippet."
        )

    def fake_fetch(url, settings, registry):
        calls["fetch"].append(url)
        evidence = (
            "Quantum processors reached 100 qubits in 2025. Quantum roadmap targets 1000 qubits."
            if "quantum" in url
            else "Ceramic electrolytes improve battery safety. Solid-state batteries avoid liquid electrolytes."
        )
        registry.record_fetch(url, evidence, read_state="retrieved")
        return evidence

    monkeypatch.setattr(retrieval_drafting, "search_web_query", fake_search)
    monkeypatch.setattr(retrieval_drafting, "fetch_web_page", fake_fetch)
    settings = _settings(
        section_retrieval_enabled=True,
        section_retrieval_queries=1,
        section_retrieval_fetch_top=1,
        section_retrieval_max_parallel=2,
        section_packet_char_budget=2000,
        section_packet_source_limit=3,
        section_packet_quotes_per_source=2,
    )
    out = nodes.retrieve_evidence_node(
        {
            "topic": "energy storage",
            "research_brief": "brief",
            "outline": {"sections": [QUANTUM_SECTION, BATTERY_SECTION]},
            "sources": [],
        },
        settings,
    )
    trace = out["retrieval_trace"]
    assert trace["enabled"] is True
    assert trace["config"]["max_parallel"] == 2 or trace["config"]["max_parallel"] == settings.section_retrieval_max_parallel
    assert trace["search_count"] == 2
    assert trace["fetch_count"] == 2
    assert trace["fetch_attempt_count"] == 2
    assert trace["failed_fetch_count"] == 0
    assert [s["index"] for s in trace["sections"]] == [0, 1]
    assert sorted(calls["search"]) == sorted(
        [QUANTUM_SECTION["queries"][0], BATTERY_SECTION["queries"][0]]
    )
    assert len(calls["fetch"]) == 2
    assert out["errors"] == []
    assert "Quantum processors reached 100 qubits in 2025." in out["section_packets"]["0"]
    assert "Ceramic electrolytes improve battery safety." in out["section_packets"]["1"]


def test_retrieve_evidence_survives_search_failure(monkeypatch):
    def raising_search(query, settings, registry):
        raise RuntimeError("search backend down")

    monkeypatch.setattr(retrieval_drafting, "search_web_query", raising_search)
    monkeypatch.setattr(retrieval_drafting, "fetch_web_page", lambda u, s, r: "")
    settings = _settings(section_retrieval_enabled=True, section_packet_char_budget=1000)
    out = nodes.retrieve_evidence_node(
        {
            "topic": "quantum",
            "research_brief": "Quantum processors reached 100 qubits.",
            "outline": {"sections": [QUANTUM_SECTION]},
            "sources": [
                {
                    "id": 1,
                    "title": "Quantum source",
                    "url": "https://example.com/q",
                    "snippet": "Quantum processors reached 100 qubits.",
                    "read_state": "retrieved",
                    "evidence": "Quantum processors reached 100 qubits in 2025.",
                }
            ],
        },
        settings,
    )
    assert any("retrieval search failed" in e for e in out["errors"])
    assert "[S1]" in out["section_packets"]["0"]


def test_route_after_outline_puts_packets_into_send_payloads():
    settings = _settings(section_words=(300, 500))
    outline = {"report_title": "T", "sections": [QUANTUM_SECTION, BATTERY_SECTION]}
    state = {
        "topic": "energy",
        "research_brief": "brief text",
        "outline": outline,
        "sources": [{"id": 1, "title": "S", "url": "https://x"}],
        "section_packets": {"0": "PACKET ZERO", "1": "PACKET ONE"},
    }
    sends = route_after_outline(state, settings)
    assert len(sends) == 2
    for i, send in enumerate(sends):
        payload = send.arg
        assert payload["packet"] == state["section_packets"][str(i)]
        assert payload["sources"] == state["sources"]
        assert payload["idx"] == i
        assert payload["word_min"] == 300 and payload["word_max"] == 500


def test_build_section_packets_separates_evidence_and_discovery_snippets():
    sources = [
        {
            "id": 1,
            "title": "Quantum evidence page",
            "url": "https://example.com/q1",
            "snippet": "quantum processors",
            "read_state": "retrieved",
            "evidence": "Quantum processors reached 100 qubits in 2025.",
        },
        {
            "id": 2,
            "title": "Quantum discovery page",
            "url": "https://example.com/q2",
            "snippet": "Quantum processors roadmap snippet from search results.",
            "read_state": "discovered",
            "evidence": "",
        },
    ]
    packet = nodes.build_section_packets(
        [QUANTUM_SECTION], "", sources, budget=2000, source_limit=5
    )["0"]
    assert "Evidence-backed sources" in packet
    assert "Discovery-only snippets" in packet
    assert packet.index("Evidence-backed sources") < packet.index("Discovery-only snippets")
    evidence_part = packet.split("Discovery-only snippets")[0]
    snippet_part = packet.split("Discovery-only snippets")[1]
    assert "[S1]" in evidence_part and "Quote:" in evidence_part
    assert "[S2]" in snippet_part and "Snippet:" in snippet_part
    assert "[S2]" not in evidence_part


def test_retrieve_evidence_fetches_existing_discovered_url_from_search_results(monkeypatch):
    calls = {"search": [], "fetch": []}

    def fake_search(query, settings, registry):
        calls["search"].append(query)
        registry.register(
            "Existing quantum source",
            "https://example.com/existing",
            "quantum processors snippet",
        )
        return (
            "Web search results:\n\n"
            "[S1] Existing quantum source\n"
            "URL: https://example.com/existing\n"
            "Quantum processors reached 100 qubits in 2025."
        )

    def fake_fetch(url, settings, registry):
        calls["fetch"].append(url)
        registry.record_fetch(
            url,
            "Quantum processors reached 100 qubits in 2025.",
            read_state="retrieved",
        )
        return "page text"

    monkeypatch.setattr(retrieval_drafting, "search_web_query", fake_search)
    monkeypatch.setattr(retrieval_drafting, "fetch_web_page", fake_fetch)
    settings = _settings(
        section_retrieval_enabled=True,
        section_retrieval_queries=2,
        section_retrieval_fetch_top=1,
        section_packet_char_budget=1800,
        section_packet_source_limit=3,
    )
    existing = {
        "id": 1,
        "title": "Existing quantum source",
        "url": "https://example.com/existing",
        "snippet": "quantum processors snippet",
        "read_state": "discovered",
        "evidence": "",
    }
    out = nodes.retrieve_evidence_node(
        {
            "topic": "quantum processors",
            "research_brief": "Quantum processors reached 100 qubits in 2025.",
            "outline": {"sections": [QUANTUM_SECTION]},
            "sources": [existing],
        },
        settings,
    )
    assert calls["fetch"] == ["https://example.com/existing"]
    items = out["sources"]
    assert items[0]["read_state"] == "retrieved"
    assert "Quantum processors reached 100 qubits in 2025." in items[0]["evidence"]
    packet = out["section_packets"]["0"]
    assert "Evidence-backed sources" in packet
    assert "Quantum processors reached 100 qubits in 2025." in packet
    assert out["errors"] == []


def test_write_section_prompt_uses_section_packet():
    settings = _settings(critic_enabled=False)
    captured = []

    def fake_invoke(messages):
        captured.append(messages)
        return FakeResp(
            " ".join(["grounded"] * 400),
            {"input_tokens": 10, "output_tokens": 100, "total_tokens": 110},
        )

    fake_llm = MagicMock()
    fake_llm.invoke.side_effect = fake_invoke
    packet = (
        "## Section Evidence Packet: 1. Quantum processors\n"
        "[S1] Quantum hardware report — https://example.com/quantum (retrieved)\n"
        '  Quote: "Quantum processors reached 100 qubits in 2025."'
    )
    state = {
        "topic": "quantum",
        "report_title": "Quantum Report",
        "idx": 0,
        "total": 1,
        "spec": QUANTUM_SECTION,
        "other_headings": [],
        "brief": "global brief text",
        "packet": packet,
        "word_min": 350,
        "word_max": 600,
        "sources": [{"id": 1, "title": "Quantum hardware report", "url": "https://example.com/quantum"}],
    }
    with patch("report_agent.retrieval_drafting.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.write_section_node(state, settings)
    prompt = next(m.content for m in captured[0] if isinstance(m, HumanMessage))
    assert "Section evidence packet" in prompt
    assert "Quantum processors reached 100 qubits in 2025." in prompt
    assert "Evidence-backed sources" in prompt
    assert "ONLY for sources listed" in prompt
    assert "global brief text" not in prompt
    assert out["sections"][0]["body"].startswith("grounded")


def test_graph_includes_retrieve_evidence_node():
    for interactive in (False, True):
        graph = build_report_graph(_settings(), interactive=interactive)
        assert "retrieve_evidence" in graph.nodes
        assert "write_section" in graph.nodes
