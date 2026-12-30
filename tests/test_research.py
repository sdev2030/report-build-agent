"""Hermetic tests for research_node stream handling and brief rescue paths."""

from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, ToolMessage

from report_agent import nodes, prompts, research_outline
from tests.helpers import settings_factory as _settings


class _FakeResponse:
    def __init__(self, content: str, usage: dict | None = None):
        self.content = content
        self.usage_metadata = usage or {}


class _StreamAgent:
    """Fake ReAct agent emitting configurable stream updates."""

    def __init__(self, chunks):
        self._chunks = chunks

    def stream(self, inp, config=None, stream_mode=None):
        for chunk in self._chunks:
            yield chunk


def _tool_call_message(content: str = "", usage=None) -> AIMessage:
    kwargs = {}
    if usage:
        kwargs["usage_metadata"] = usage
    return AIMessage(
        content=content,
        tool_calls=[{"name": "web_search", "args": {"query": "x"}, "id": "call_1"}],
        **kwargs,
    )


def _tool_message(content: str = "tool result") -> ToolMessage:
    return ToolMessage(content=content, name="web_search", tool_call_id="call_1")



def _run_research(chunks, distill_response=None):
    """Run research_node with fake agent/LLM and return (output, llm_mock)."""
    agent = _StreamAgent(chunks)
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = distill_response or _FakeResponse("")

    with patch.object(research_outline, "get_llm_with_fallback", return_value=fake_llm), patch.object(
        research_outline, "create_agent", lambda *a, **k: agent
    ):
        out = nodes.research_node({"topic": "test topic"}, _settings())
    return out, fake_llm


def test_final_brief_captured_without_distillation():
    chunks = [
        {"model": {"messages": [_tool_call_message(usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15})]}},
        {"tools": {"messages": [_tool_message("result text")]}},
        {"model": {"messages": [AIMessage(
            content="FINAL BRIEF: key facts",
            usage_metadata={"input_tokens": 8, "output_tokens": 4, "total_tokens": 12},
        )]}},
    ]
    out, distill_llm = _run_research(chunks)

    assert out["research_brief"] == "FINAL BRIEF: key facts"
    assert out["errors"] == []
    assert out["usage"]["total_tokens"] == 27
    distill_llm.invoke.assert_not_called()


def test_recursion_cutoff_distills_partial_tool_notes():
    chunks = [
        {"model": {"messages": [_tool_call_message()]}},
        {"tools": {"messages": [_tool_message("partial result")]}},
    ]
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = _FakeResponse(
        "DISTILLED BRIEF",
        {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
    )
    agent = _StreamAgent(chunks)

    def raising_stream(*args, **kwargs):
        yield chunks[0]
        yield chunks[1]
        raise RuntimeError("recursion limit reached")

    agent.stream = raising_stream

    with patch.object(research_outline, "get_llm_with_fallback", return_value=fake_llm), patch.object(
        research_outline, "create_agent", lambda *a, **k: agent
    ):
        out = nodes.research_node({"topic": "test topic"}, _settings())

    assert out["research_brief"] == "DISTILLED BRIEF"
    assert any("research agent stopped early" in e for e in out["errors"])
    assert out["usage"]["total_tokens"] == 5
    fake_llm.invoke.assert_called_once()


def test_rescue_material_budgeted_across_all_tool_notes():
    chunks: list[dict] = [{"model": {"messages": [_tool_call_message()]}}]
    chunks.extend(
        {"tools": {"messages": [_tool_message(f"NOTE{i}: " + "x" * 950)]}}
        for i in range(12)
    )
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = _FakeResponse(
        "DISTILLED BRIEF", {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
    )
    agent = _StreamAgent(chunks)

    def raising_stream(*args, **kwargs):
        for chunk in chunks:
            yield chunk
        raise RuntimeError("recursion limit reached")

    agent.stream = raising_stream
    settings = _settings()
    with patch.object(research_outline, "get_llm_with_fallback", return_value=fake_llm), patch.object(
        research_outline, "create_agent", lambda *a, **k: agent
    ):
        out = nodes.research_node({"topic": "test topic"}, settings)

    prompt = fake_llm.invoke.call_args[0][0][1].content
    material = prompt.split("---\n")[1].strip()
    assert len(material) <= settings.brief_char_budget
    assert all(f"NOTE{i}" in material for i in range(12))
    assert out["research_brief"] == "DISTILLED BRIEF"


def test_no_brief_and_no_tool_notes_uses_fallback_message():
    chunks = [
        {"model": {"messages": [_tool_call_message()]}},
    ]
    out, distill_llm = _run_research(chunks)

    assert "No usable research brief was produced" in out["research_brief"]
    assert out["errors"]
    distill_llm.invoke.assert_not_called()


def test_research_query_decomposition_uses_current_year(monkeypatch):
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2031, 1, 1)

    monkeypatch.setattr(prompts, "datetime", FixedDateTime)
    queries = prompts.decompose_research_queries("fusion energy")
    assert any("latest developments 2031" in q for q in queries)
