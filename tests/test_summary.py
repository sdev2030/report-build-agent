"""Hermetic tests for summary digest coverage and section heading cleanup."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from langchain_core.messages import HumanMessage

from report_agent import nodes
from report_agent.config import Settings


class FakeResp:
    def __init__(self, content: str, usage: dict | None = None):
        self.content = content
        self.usage_metadata = usage or {}


def _settings(**overrides) -> Settings:
    s = Settings()
    s.db_path = ""
    for key, value in overrides.items():
        setattr(s, key, value)
    return s


def test_summary_digest_includes_head_tail_objective_and_key_points():
    settings = _settings(summary_digest_char_budget=1200)
    sections = [
        {
            "heading": "1. Alpha",
            "body": "HEAD_ONE " + "filler " * 200 + "TAIL_ONE",
            "index": 0,
        },
        {
            "heading": "2. Beta",
            "body": "HEAD_TWO " + "filler " * 200 + "TAIL_TWO",
            "index": 1,
        },
    ]
    outline = {
        "report_title": "Summary Report",
        "sections": [
            {
                "heading": "1. Alpha",
                "objective": "OBJ_MARKER",
                "key_points": ["KP_MARKER"],
            },
            {
                "heading": "2. Beta",
                "objective": "OBJ_TWO",
                "key_points": ["KP_TWO"],
            },
        ],
    }

    captured = []

    def fake_invoke(messages):
        captured.append(messages)
        return FakeResp(
            "EXECUTIVE SUMMARY",
            {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )

    fake_llm = MagicMock()
    fake_llm.invoke.side_effect = fake_invoke

    with patch("report_agent.nodes.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.synthesize_summary_node(
            {"topic": "T", "outline": outline, "sections": sections}, settings
        )

    prompt = next(m.content for m in captured[0] if isinstance(m, HumanMessage))
    assert "OBJ_MARKER" in prompt
    assert "KP_MARKER" in prompt
    assert "HEAD_ONE" in prompt
    assert "TAIL_ONE" in prompt
    assert "HEAD_TWO" in prompt
    assert "TAIL_TWO" in prompt
    assert "middle omitted" in prompt
    assert out["summary"] == "EXECUTIVE SUMMARY"
    assert out["usage"]["total_tokens"] == 15


def test_summary_fallback_excerpt_includes_tail():
    settings = _settings()
    sections = [
        {"heading": "1. A", "body": "START " + "x " * 300 + "END_MARKER", "index": 0},
    ]
    fake_llm = MagicMock()
    fake_llm.invoke.side_effect = RuntimeError("down")
    with patch("report_agent.nodes.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.synthesize_summary_node(
            {"topic": "T", "outline": {}, "sections": sections}, settings
        )
    assert out["summary"].startswith("START")
    assert "END_MARKER" in out["summary"]
    assert "middle omitted" in out["summary"]


def test_write_section_strips_duplicate_generated_heading_and_counts_usage():
    settings = _settings(critic_enabled=False)
    fake_llm = MagicMock()
    fake_llm.invoke.return_value = FakeResp(
        "### 2. Topic Name\n\n" + " ".join(["word"] * 400),
        {"input_tokens": 10, "output_tokens": 100, "total_tokens": 110},
    )
    state = {
        "topic": "topic",
        "report_title": "Title",
        "idx": 1,
        "total": 3,
        "spec": {"heading": "2. Topic Name", "objective": "o", "key_points": ["p"]},
        "other_headings": ["1. Intro", "3. End"],
        "brief": "",
        "word_min": 350,
        "word_max": 600,
        "sources": [],
    }
    with patch("report_agent.nodes.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.write_section_node(state, settings)

    body = out["sections"][0]["body"]
    assert not body.startswith("###")
    assert body.startswith("word")
    assert out["usage"]["total_tokens"] == 110
    assert out["errors"] == []
