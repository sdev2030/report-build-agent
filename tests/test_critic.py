"""Tests for the per-section critic / retry logic in nodes._critic_maybe_retry."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from report_agent.config import Settings
from report_agent.retrieval_drafting import _critic_maybe_retry


def _make_settings(**overrides) -> Settings:
    s = Settings()
    s.db_path = ""  # disable persistence in tests
    s.critic_enabled = True
    s.critic_min_score = 5.0
    s.critic_max_tokens = 256
    for k, v in overrides.items():
        setattr(s, k, v)
    return s


def _fake_resp(text: str, usage: dict | None = None):
    """Create a mock LLM response with .content and .usage_metadata."""
    msg = MagicMock()
    msg.content = text
    msg.usage_metadata = usage or {}
    return msg


class TestCriticThreshold:
    def test_default_threshold_matches_ten_point_scale(self):
        assert Settings().critic_min_score == 5.0


class TestCriticMaybeRetry:
    """Unit tests for _critic_maybe_retry."""

    def test_high_score_no_retry(self):
        """When the critic gives a high score, the original body is returned unchanged."""
        settings = _make_settings(critic_min_score=5.0)
        body = "A perfectly fine section body with enough content. " * 10
        spec = {"heading": "Test", "objective": "test", "key_points": ["p1"]}

        critic_llm = MagicMock()
        critic_llm.invoke.return_value = _fake_resp(
            '{"score": 8.0, "issues": [], "suggestions": ""}'
        )
        writer_llm = MagicMock()

        with patch("report_agent.retrieval_drafting.get_llm_with_fallback", return_value=critic_llm):
            result = _critic_maybe_retry(
                llm=writer_llm,
                base_prompt="prompt",
                spec=spec,
                body=body,
                word_min=350,
                word_max=600,
                settings=settings,
                errors=[],
            )
        assert result == body
        writer_llm.invoke.assert_not_called()
        assert critic_llm.invoke.call_count == 1

    def test_low_score_triggers_retry(self):
        """When the critic gives a low score, a retry with critique is attempted."""
        settings = _make_settings(critic_min_score=5.0)
        body = "A decent but not great section. " * 10
        spec = {"heading": "Test", "objective": "test", "key_points": ["p1"]}
        improved_body = " ".join(["improved"] * 400)

        critic_llm = MagicMock()
        critic_llm.invoke.return_value = _fake_resp(
            '{"score": 0.3, "issues": ["too short", "missing key point"], "suggestions": "Add more detail"}'
        )
        writer_llm = MagicMock()
        writer_llm.invoke.return_value = _fake_resp(improved_body)

        errors: list[str] = []
        with patch("report_agent.retrieval_drafting.get_llm_with_fallback", return_value=critic_llm):
            result = _critic_maybe_retry(
                llm=writer_llm,
                base_prompt="prompt",
                spec=spec,
                body=body,
                word_min=350,
                word_max=600,
                settings=settings,
                errors=errors,
            )
        assert result == improved_body.strip()  # node strips the body
        assert writer_llm.invoke.call_count == 1
        assert any("critic retried" in e for e in errors)

    def test_critic_llm_failure_raises(self):
        """If the critic LLM call fails, the exception propagates to the caller."""
        settings = _make_settings()
        body = "Some section body content that is long enough. " * 10
        spec = {"heading": "Test", "objective": "test", "key_points": ["p1"]}

        critic_llm = MagicMock()
        critic_llm.invoke.side_effect = ConnectionError("server down")
        writer_llm = MagicMock()

        with pytest.raises(ConnectionError):
            with patch("report_agent.retrieval_drafting.get_llm_with_fallback", return_value=critic_llm):
                _critic_maybe_retry(
                    llm=writer_llm,
                    base_prompt="prompt",
                    spec=spec,
                    body=body,
                    word_min=350,
                    word_max=600,
                    settings=settings,
                    errors=[],
                )

    def test_critic_invalid_json_returns_original(self):
        """If the critic returns unparseable text, the original body is kept."""
        settings = _make_settings()
        body = "A section body with sufficient length for testing purposes. " * 10
        spec = {"heading": "Test", "objective": "test", "key_points": ["p1"]}

        critic_llm = MagicMock()
        critic_llm.invoke.return_value = _fake_resp("I cannot score this properly")
        writer_llm = MagicMock()

        with patch("report_agent.retrieval_drafting.get_llm_with_fallback", return_value=critic_llm):
            result = _critic_maybe_retry(
                llm=writer_llm,
                base_prompt="prompt",
                spec=spec,
                body=body,
                word_min=350,
                word_max=600,
                settings=settings,
                errors=[],
            )
        assert result == body
        writer_llm.invoke.assert_not_called()

    def test_non_finite_critic_score_returns_original(self):
        """Non-finite critic scores are rejected before deciding whether to retry."""
        settings = _make_settings()
        body = "A section body with sufficient length for testing purposes. " * 10
        spec = {"heading": "Test", "objective": "test", "key_points": ["p1"]}

        for raw_score in ("NaN", "Infinity"):
            critic_llm = MagicMock()
            critic_llm.invoke.return_value = _fake_resp(
                f'{{"score": {raw_score}, "issues": ["bad"], "suggestions": "fix"}}'
            )
            writer_llm = MagicMock()
            with patch(
                "report_agent.retrieval_drafting.get_llm_with_fallback",
                return_value=critic_llm,
            ):
                result = _critic_maybe_retry(
                    llm=writer_llm,
                    base_prompt="prompt",
                    spec=spec,
                    body=body,
                    word_min=350,
                    word_max=600,
                    settings=settings,
                    errors=[],
                )
            assert result == body
            writer_llm.invoke.assert_not_called()

    def test_boolean_critic_score_returns_original(self):
        """Boolean critic scores are rejected before deciding whether to retry."""
        settings = _make_settings()
        body = "A section body with sufficient length for testing purposes. " * 10
        spec = {"heading": "Test", "objective": "test", "key_points": ["p1"]}

        critic_llm = MagicMock()
        critic_llm.invoke.return_value = _fake_resp(
            '{"score": true, "issues": ["bad"], "suggestions": "fix"}'
        )
        writer_llm = MagicMock()
        with patch(
            "report_agent.retrieval_drafting.get_llm_with_fallback",
            return_value=critic_llm,
        ):
            result = _critic_maybe_retry(
                llm=writer_llm,
                base_prompt="prompt",
                spec=spec,
                body=body,
                word_min=350,
                word_max=600,
                settings=settings,
                errors=[],
            )
        assert result == body
        writer_llm.invoke.assert_not_called()

    def test_retry_fails_falls_back_to_original(self):
        """If the retry LLM call fails, the original body is returned."""
        settings = _make_settings()
        body = "A section body that needs improvement somehow. " * 10
        spec = {"heading": "Test", "objective": "test", "key_points": ["p1"]}

        critic_llm = MagicMock()
        critic_llm.invoke.return_value = _fake_resp(
            '{"score": 0.1, "issues": ["bad"], "suggestions": "fix it"}'
        )
        writer_llm = MagicMock()
        writer_llm.invoke.side_effect = RuntimeError("LLM timeout")

        errors: list[str] = []
        with patch("report_agent.retrieval_drafting.get_llm_with_fallback", return_value=critic_llm):
            result = _critic_maybe_retry(
                llm=writer_llm,
                base_prompt="prompt",
                spec=spec,
                body=body,
                word_min=350,
                word_max=600,
                settings=settings,
                errors=errors,
            )
        assert result == body

    def test_retry_body_too_short_keeps_original(self):
        """If the retry produces a body < 120 chars, the original is kept."""
        settings = _make_settings()
        body = "A long enough section body for the test to pass. " * 10
        spec = {"heading": "Test", "objective": "test", "key_points": ["p1"]}

        critic_llm = MagicMock()
        critic_llm.invoke.return_value = _fake_resp(
            '{"score": 0.2, "issues": ["weak"], "suggestions": "expand"}'
        )
        writer_llm = MagicMock()
        writer_llm.invoke.return_value = _fake_resp("too short")

        with patch("report_agent.retrieval_drafting.get_llm_with_fallback", return_value=critic_llm):
            result = _critic_maybe_retry(
                llm=writer_llm,
                base_prompt="prompt",
                spec=spec,
                body=body,
                word_min=350,
                word_max=600,
                settings=settings,
                errors=[],
            )
        assert result == body

    def test_critic_and_retry_usage_accounted(self):
        settings = _make_settings()
        body = " ".join(["word"] * 400)
        spec = {"heading": "Test", "objective": "test", "key_points": ["p1"]}
        critic_llm = MagicMock()
        critic_llm.invoke.return_value = _fake_resp(
            '{"score": 2.0, "issues": ["weak"], "suggestions": "expand"}',
            usage={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        )
        writer_llm = MagicMock()
        writer_llm.invoke.return_value = _fake_resp(
            " ".join(["better"] * 400),
            usage={"input_tokens": 200, "output_tokens": 300, "total_tokens": 500},
        )
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        with patch("report_agent.retrieval_drafting.get_llm_with_fallback", return_value=critic_llm):
            result = _critic_maybe_retry(
                llm=writer_llm,
                base_prompt="prompt",
                spec=spec,
                body=body,
                word_min=350,
                word_max=600,
                settings=settings,
                errors=[],
                usage=usage,
            )
        assert result != body
        assert usage == {
            "prompt_tokens": 300,
            "completion_tokens": 320,
            "total_tokens": 620,
        }

    def test_retry_outside_word_budget_keeps_original(self):
        settings = _make_settings()
        body = " ".join(["word"] * 400)
        spec = {"heading": "Test", "objective": "test", "key_points": ["p1"]}
        critic_llm = MagicMock()
        critic_llm.invoke.return_value = _fake_resp(
            '{"score": 2.0, "issues": ["weak"], "suggestions": "expand"}'
        )
        writer_llm = MagicMock()
        writer_llm.invoke.return_value = _fake_resp(" ".join(["short"] * 60))
        errors = []
        with patch("report_agent.retrieval_drafting.get_llm_with_fallback", return_value=critic_llm):
            result = _critic_maybe_retry(
                llm=writer_llm,
                base_prompt="prompt",
                spec=spec,
                body=body,
                word_min=350,
                word_max=600,
                settings=settings,
                errors=errors,
            )
        assert result == body
        assert any("retry rejected" in e and "word" in e for e in errors)

    def test_retry_with_orphan_citation_keeps_original(self):
        settings = _make_settings()
        body = " ".join(["word"] * 400)
        spec = {"heading": "Test", "objective": "test", "key_points": ["p1"]}
        critic_llm = MagicMock()
        critic_llm.invoke.return_value = _fake_resp(
            '{"score": 2.0, "issues": ["weak"], "suggestions": "expand"}'
        )
        writer_llm = MagicMock()
        writer_llm.invoke.return_value = _fake_resp(" ".join(["word"] * 400) + " [S99]")
        sources = [{"id": 1, "title": "S1", "url": "https://x1.com"}]
        errors = []
        with patch("report_agent.retrieval_drafting.get_llm_with_fallback", return_value=critic_llm):
            result = _critic_maybe_retry(
                llm=writer_llm,
                base_prompt="prompt",
                spec=spec,
                body=body,
                word_min=350,
                word_max=600,
                settings=settings,
                errors=errors,
                sources=sources,
            )
        assert result == body
        assert any("retry rejected" in e and "[S99]" in e for e in errors)
