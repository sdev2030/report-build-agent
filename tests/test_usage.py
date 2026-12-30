"""Tests for token/cost accounting (_merge_usage reducer + render_markdown footer)."""

from __future__ import annotations

from report_agent.config import Settings
from report_agent.report import render_markdown
from report_agent.state import _merge_usage
from report_agent.usage import zero_usage


class TestMergeUsageReducer:
    def test_initial_empty(self):
        assert _merge_usage(None, None) == {}

    def test_merge_two(self):
        left = {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}
        right = {"prompt_tokens": 200, "completion_tokens": 80, "total_tokens": 280}
        result = _merge_usage(left, right)
        assert result["prompt_tokens"] == 300
        assert result["completion_tokens"] == 130
        assert result["total_tokens"] == 430

    def test_merge_with_none_left(self):
        right = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        result = _merge_usage(None, right)
        assert result["prompt_tokens"] == 10
        assert result["total_tokens"] == 15

    def test_merge_with_none_right(self):
        left = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        result = _merge_usage(left, None)
        assert result["prompt_tokens"] == 10
        assert result["total_tokens"] == 15

    def test_merge_accumulates(self):
        """Simulate multiple parallel tasks contributing usage."""
        acc = {}
        for _ in range(5):
            acc = _merge_usage(acc, {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150})
        assert acc["prompt_tokens"] == 500
        assert acc["completion_tokens"] == 250
        assert acc["total_tokens"] == 750

    def test_handles_string_numeric(self):
        """Usage values might come as strings from some sources."""
        left = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        right = {"prompt_tokens": "100", "completion_tokens": "50", "total_tokens": "150"}
        result = _merge_usage(left, right)
        assert result["prompt_tokens"] == 100
        assert result["completion_tokens"] == 50
        assert result["total_tokens"] == 150


def test_zero_usage_returns_fresh_accumulator():
    first = zero_usage()
    second = zero_usage()
    assert first == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    assert first is not second
    first["prompt_tokens"] = 10
    assert second["prompt_tokens"] == 0


class TestRenderMarkdownTokenFooter:
    def _state(self, usage=None):
        return {
            "topic": "Test Topic",
            "outline": {"report_title": "Test Report", "sections": []},
            "sections": [
                {"heading": "Section 1", "body": "Content here. [S1]", "index": 0},
            ],
            "summary": "A summary.",
            "sources": [{"id": 1, "title": "Src", "url": "https://x.com"}],
            "errors": [],
            "usage": usage or {},
        }

    def test_footer_present_with_usage(self):
        settings = Settings()
        state = self._state(usage={"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500})
        md = render_markdown(state, settings)
        assert "LLM usage:" in md
        assert "1,000 prompt" in md
        assert "500 completion" in md
        assert "1,500 total tokens" in md

    def test_footer_absent_without_usage(self):
        settings = Settings()
        state = self._state(usage={})
        md = render_markdown(state, settings)
        assert "LLM usage:" not in md

    def test_footer_absent_with_zero_tokens(self):
        settings = Settings()
        state = self._state(usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
        md = render_markdown(state, settings)
        assert "LLM usage:" not in md
