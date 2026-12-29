"""Hermetic tests for per-node reasoning policy, token budgets, and caching."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import HumanMessage

from report_agent.cache import TTLResponseCache
from report_agent.citations import SourceRegistry
from report_agent.config import Settings
from report_agent.llm import (
    LLM_CACHE,
    _CachedBoundRunnable,
    _CachedChatModel,
    _FallbackChatModel,
    _resolve_reasoning_effort,
    _resolve_thinking,
    clear_llm_cache,
    get_llm,
)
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


def _settings(**overrides) -> Settings:
    s = Settings()
    s.db_path = ""
    for key, value in overrides.items():
        setattr(s, key, value)
    return s


def test_settings_node_budgets_and_cache_fields_clamped():
    s = Settings(
        db_path="",
        thinking_nodes="Research, research, PLAN_OUTLINE,,",
        reasoning_efforts="Research=HIGH, PLAN_OUTLINE=low, bad=extreme, write_section=none",
        research_max_tokens=0,
        summary_max_tokens=0,
        revise_max_tokens=0,
        run_token_budget=-10,
        run_deadline_s=-2,
        section_retrieval_max_parallel=0,
        llm_cache_ttl_s=0,
        llm_cache_max_entries=0,
        web_cache_ttl_s=0,
        web_cache_max_entries=0,
    )
    assert s.thinking_nodes == "research,plan_outline"
    assert s.reasoning_efforts == "research=high,plan_outline=low,write_section=none"
    assert s.research_max_tokens == 1
    assert s.summary_max_tokens == 1
    assert s.revise_max_tokens == 1
    assert s.run_token_budget == 0
    assert s.run_deadline_s == 0
    assert s.section_retrieval_max_parallel == 1
    assert s.llm_cache_ttl_s == 1
    assert s.llm_cache_max_entries == 1
    assert s.web_cache_ttl_s == 1
    assert s.web_cache_max_entries == 1


def test_per_node_thinking_policy_defaults():
    s = Settings()
    assert s.thinking_nodes == "research,plan_outline,evaluate_report"
    assert _resolve_thinking(s, "research") is True
    assert _resolve_thinking(s, "plan_outline") is True
    assert _resolve_thinking(s, "evaluate_report") is True
    assert _resolve_thinking(s, "write_section") is False
    assert _resolve_thinking(s, "critic") is False
    assert _resolve_thinking(s, "synthesize_summary") is False
    assert _resolve_thinking(s, "semantic_verify") is True

    research_client = get_llm(s, node="research")
    assert research_client.extra_body["chat_template_kwargs"]["enable_thinking"] is True
    assert research_client.extra_body["reasoning_effort"] == "high"
    drafting_client = get_llm(s, node="write_section")
    assert drafting_client.extra_body["chat_template_kwargs"]["enable_thinking"] is False
    assert drafting_client.extra_body["reasoning_effort"] == "none"
    evaluator_client = get_llm(s, node="evaluate_report")
    assert evaluator_client.extra_body["reasoning_effort"] == "medium"
    semantic_client = get_llm(s, node="semantic_verify")
    assert semantic_client.extra_body["reasoning_effort"] == "low"

    # Empty per-node policy falls back to the global enable_thinking flag.
    s.thinking_nodes = ""
    s.enable_thinking = True
    assert _resolve_thinking(s, "write_section") is True
    assert get_llm(s, node="write_section").extra_body["chat_template_kwargs"]["enable_thinking"] is True


def test_llm_cache_hits_same_messages_and_separates_token_budgets():
    s = _settings(llm_cache_enabled=True)
    base = MagicMock()
    base.invoke.return_value = "response-one"
    client = _CachedChatModel(
        base, s, node="write_section", thinking=False, temperature=0.2, max_tokens=100
    )
    messages = [HumanMessage(content="same prompt")]
    assert client.invoke(messages) == "response-one"
    assert client.invoke([HumanMessage(content="same prompt")]) == "response-one"
    assert base.invoke.call_count == 1

    base.invoke.return_value = "response-two"
    assert client.invoke([HumanMessage(content="same prompt")]) == "response-one"
    assert client.invoke([HumanMessage(content="different prompt")]) == "response-two"
    assert base.invoke.call_count == 2

    # Same messages with a different token budget must not share a cache entry.
    client2 = _CachedChatModel(
        base, s, node="write_section", thinking=False, temperature=0.2, max_tokens=200
    )
    base.invoke.return_value = "response-three"
    assert client2.invoke([HumanMessage(content="same prompt")]) == "response-three"
    assert base.invoke.call_count == 3


def test_llm_cache_disabled_does_not_cache():
    s = _settings(llm_cache_enabled=False)
    base = MagicMock()
    base.invoke.return_value = "fresh"
    client = _CachedChatModel(
        base, s, node="write_section", thinking=False, temperature=0.2, max_tokens=100
    )
    messages = [HumanMessage(content="same prompt")]
    client.invoke(messages)
    client.invoke(messages)
    assert base.invoke.call_count == 2
    assert LLM_CACHE.size() == 0


def test_fallback_wrapper_caches_and_preserves_failover():
    s = _settings(llm_cache_enabled=True)
    primary = MagicMock()
    fallback = MagicMock()
    fallback.openai_api_base = "http://fallback/v1"
    primary.invoke.return_value = "primary-result"
    client = _FallbackChatModel(
        primary,
        fallback,
        cache_settings=s,
        node="research",
        thinking=True,
        temperature=0.0,
        max_tokens=8192,
    )
    messages = [HumanMessage(content="research prompt")]
    assert client.invoke(messages) == "primary-result"
    assert client.invoke([HumanMessage(content="research prompt")]) == "primary-result"
    assert primary.invoke.call_count == 1
    assert fallback.invoke.call_count == 0

    clear_llm_cache()
    primary.invoke.side_effect = ConnectionError("primary down")
    fallback.invoke.return_value = "fallback-result"
    assert client.invoke([HumanMessage(content="new prompt")]) == "fallback-result"
    assert fallback.invoke.call_count == 1


def test_llm_cache_is_keyed_by_node_policy_and_serializes_messages():
    s = _settings(llm_cache_enabled=True)
    base = MagicMock()
    base.invoke.return_value = "ok"
    msgs = [
        HumanMessage(content="hello"),
        HumanMessage(content=[{"type": "text", "text": "world"}]),
    ]
    client_a = _CachedChatModel(base, s, node="write_section", thinking=False, max_tokens=50)
    client_b = _CachedChatModel(base, s, node="critic", thinking=True, max_tokens=50)
    client_a.invoke(msgs)
    client_a.invoke(msgs)
    assert base.invoke.call_count == 1
    client_b.invoke(msgs)
    assert base.invoke.call_count == 2
    # Ensure cache payload remains JSON-serializable.
    key = client_a._key(msgs, {})
    json.loads(key)


def test_reasoning_effort_resolution_and_explicit_override():
    s = Settings()
    assert _resolve_reasoning_effort(s, "research") == "high"
    assert _resolve_reasoning_effort(s, "plan_outline") == "medium"
    assert _resolve_reasoning_effort(s, "evaluate_report") == "medium"
    assert _resolve_reasoning_effort(s, "semantic_verify") == "low"
    assert _resolve_reasoning_effort(s, "write_section") == "none"
    assert _resolve_reasoning_effort(s, "research", reasoning_effort="none") == "none"
    assert _resolve_reasoning_effort(s, "write_section", thinking=True) == "high"


class _FakeTool:
    name = "web_search"


def test_bound_tool_stream_cache_reuses_chunks():
    s = _settings(llm_cache_enabled=True)
    base = MagicMock()
    fake_bound = MagicMock()
    fake_bound.stream.return_value = iter(["chunk-a", "chunk-b"])
    base.bind_tools.return_value = fake_bound
    client = _CachedChatModel(
        base, s, node="research", thinking=True, reasoning_effort="high", max_tokens=100
    )
    bound = client.bind_tools([_FakeTool()])
    assert isinstance(bound, _CachedBoundRunnable)
    msgs = [HumanMessage(content="research turn")]
    assert list(bound.stream(msgs)) == ["chunk-a", "chunk-b"]
    assert list(bound.stream([HumanMessage(content="research turn")])) == [
        "chunk-a",
        "chunk-b",
    ]
    assert fake_bound.stream.call_count == 1
    # Cache payload with bound signature remains JSON-serializable.
    json.loads(bound._key(msgs, {}))


def test_fallback_bound_stream_cache_preserves_failover():
    s = _settings(llm_cache_enabled=True)
    primary = MagicMock()
    fallback = MagicMock()
    fallback.openai_api_base = "http://fallback/v1"
    primary_bound = MagicMock()
    fallback_bound = MagicMock()
    primary_bound.stream.return_value = iter(["primary-chunk"])
    fallback_bound.stream.return_value = iter(["fallback-chunk"])
    primary.bind_tools.return_value = primary_bound
    fallback.bind_tools.return_value = fallback_bound
    client = _FallbackChatModel(
        primary,
        fallback,
        cache_settings=s,
        node="research",
        thinking=True,
        reasoning_effort="high",
        temperature=0.0,
        max_tokens=100,
    )
    bound = client.bind_tools([_FakeTool()])
    assert isinstance(bound, _CachedBoundRunnable)
    msgs = [HumanMessage(content="research turn")]
    assert list(bound.stream(msgs)) == ["primary-chunk"]
    assert list(bound.stream([HumanMessage(content="research turn")])) == [
        "primary-chunk",
    ]
    assert primary_bound.stream.call_count == 1
    assert fallback_bound.stream.call_count == 0


def test_ttl_cache_prunes_and_expires(monkeypatch):
    cache = TTLResponseCache(max_entries=2, ttl_s=10)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("c", 3)
    assert cache.size() == 2
    assert cache.get("a") is None
    assert cache.get("c") == 3

    import report_agent.cache as cache_mod

    now = [1000.0]
    monkeypatch.setattr(cache_mod.time, "time", lambda: now[0])
    cache.set("x", "val", ttl_s=5)
    assert cache.get("x") == "val"
    now[0] += 6
    assert cache.get("x") is None


def test_web_fetch_cache_hit_skips_http_request(monkeypatch):
    def fake_getaddrinfo(host, port, **kwargs):
        return [(2, 1, 0, "", ("93.184.216.34", port))]

    monkeypatch.setattr(tools.socket, "getaddrinfo", fake_getaddrinfo)
    body = b"<html><body><p>" + b"Quantum processors reached 100 qubits in 2025. " * 10 + b"</p></body></html>"
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return FakeResponse(200, {"content-type": "text/html"}, chunks=[body])

    monkeypatch.setattr(tools, "_request_get", fake_get)
    s = _settings(web_cache_enabled=True)
    reg = SourceRegistry()
    out1 = tools._web_fetch("https://example.com/q", s, reg)
    out2 = tools._web_fetch("https://example.com/q", s, reg)
    assert "Quantum processors reached 100 qubits" in out1
    assert out1 == out2
    assert len(calls) == 1
    assert reg.items()[0]["read_state"] == "retrieved"
    assert "Quantum processors reached 100 qubits in 2025." in reg.items()[0]["evidence"]


def test_web_fetch_cache_disabled_refetches(monkeypatch):
    def fake_getaddrinfo(host, port, **kwargs):
        return [(2, 1, 0, "", ("93.184.216.34", port))]

    monkeypatch.setattr(tools.socket, "getaddrinfo", fake_getaddrinfo)
    body = b"<html><body><p>" + b"Cache disabled page content text. " * 15 + b"</p></body></html>"
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return FakeResponse(200, {"content-type": "text/html"}, chunks=[body])

    monkeypatch.setattr(tools, "_request_get", fake_get)
    s = _settings(web_cache_enabled=False)
    reg = SourceRegistry()
    tools._web_fetch("https://example.com/no-cache", s, reg)
    tools._web_fetch("https://example.com/no-cache", s, reg)
    assert len(calls) == 2


def test_search_cache_hit_skips_ddgs(monkeypatch):
    import ddgs

    calls = []

    class FakeDDGS:
        def __init__(self, timeout=None):
            calls.append(("init", timeout))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def text(self, query, max_results=None):
            calls.append(("text", query, max_results))
            return [
                {
                    "title": "Quantum source",
                    "href": "https://example.com/q",
                    "body": "Quantum processors reached 100 qubits in 2025.",
                }
            ]

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    s = _settings(web_cache_enabled=True)
    reg = SourceRegistry()
    out1 = tools._web_search("quantum processors", s, reg)
    out2 = tools._web_search("quantum processors", s, reg)
    assert "[S1]" in out1 and "[S1]" in out2
    assert len([c for c in calls if c[0] == "init"]) == 1
    assert len([c for c in calls if c[0] == "text"]) == 1
    assert len(reg.items()) == 1


def test_clear_llm_cache_empties_entries():
    LLM_CACHE.set("key", "value")
    assert LLM_CACHE.get("key") == "value"
    clear_llm_cache()
    assert LLM_CACHE.size() == 0
