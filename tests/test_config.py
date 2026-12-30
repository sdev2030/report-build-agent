"""Tests for Settings invariants, outline validation, and fallback outlines."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from langchain_core.messages import HumanMessage

from report_agent import nodes
from report_agent.cli import _apply_cli_overrides, build_parser
from report_agent.config import Settings
from report_agent.nodes import fallback_outline, normalize_outline


class FakeResp:
    def __init__(self, content: str, usage: dict | None = None):
        self.content = content
        self.usage_metadata = usage or {}


def test_settings_invariants_are_clamped():
    s = Settings(
        min_sections=0,
        max_sections=0,
        target_sections=5,
        critic_min_score=99,
        temperature=-1,
        max_research_steps=-5,
        web_fetch_max_bytes=0,
        web_fetch_timeout_s=0,
        max_concurrent_runs=0,
        max_queued_runs=-1,
        task_ttl_seconds=-3,
        max_stored_tasks=-1,
        health_probe_timeout_s=0,
        section_words=(600, 100),
        brief_char_budget=1,
        summary_digest_char_budget=1,
        summary_word_min=0,
        summary_word_max=-5,
    )
    assert s.min_sections == 1
    assert s.max_sections == 1
    assert s.target_sections == 1
    assert s.critic_min_score == 10.0
    assert s.temperature == 0.0
    assert s.max_research_steps == 1
    assert s.web_fetch_max_bytes == 1
    assert s.web_fetch_timeout_s == 1
    assert s.max_concurrent_runs == 1
    assert s.max_queued_runs == 0
    assert s.task_ttl_seconds == 0
    assert s.max_stored_tasks == 0
    assert s.health_probe_timeout_s == 1
    assert s.section_words == (600, 600)
    assert s.brief_char_budget == 100
    assert s.summary_digest_char_budget == 400
    assert s.summary_word_min == 1
    assert s.summary_word_max == 1


def test_sota_budget_and_overlap_defaults():
    s = Settings(db_path="")
    assert s.outline_max_tokens == 8192
    assert s.evaluator_max_tokens == 12288
    assert s.evaluator_overview_char_budget == 8000
    assert s.evidence_min_overlap == 0.35
    assert s.evidence_min_coverage == 0.4
    assert s.summary_word_min == 150
    assert s.summary_word_max == 250
    assert s.max_research_steps == 48
    assert s.section_retrieval_queries == 3
    assert s.section_retrieval_fetch_top == 3
    assert s.section_packet_char_budget == 9000
    assert s.section_packet_source_limit == 8
    assert s.section_packet_quotes_per_source == 3
    assert s.section_retrieval_max_parallel == 4
    assert s.web_fetch_max_chars == 12000
    assert s.semantic_max_tokens == 12288
    assert s.semantic_max_claims == 25
    assert s.semantic_evidence_char_budget == 12000
    assert s.run_token_budget == 500_000
    assert s.run_deadline_s == 2400
    assert "research=high" in s.reasoning_efforts
    assert "plan_outline=medium" in s.reasoning_efforts
    assert "evaluate_report=medium" in s.reasoning_efforts
    assert "semantic_verify=low" in s.reasoning_efforts
    assert s.revise_human_edits is False


def test_settings_min_greater_than_max_is_normalized():
    s = Settings(min_sections=6, max_sections=3, target_sections=4)
    assert s.min_sections == 6
    assert s.max_sections == 6
    assert s.target_sections == 6


def test_settings_section_words_defaults_and_env_overrides(monkeypatch):
    s = Settings()
    assert s.section_words == (350, 600)
    monkeypatch.setenv("SECTION_WORD_MIN", "300")
    monkeypatch.setenv("SECTION_WORD_MAX", "500")
    s2 = Settings()
    assert s2.section_words == (300, 500)


def test_normalize_outline_rejects_invalid_shapes():
    s = Settings()
    assert normalize_outline("not a dict", "topic", s) is None
    assert normalize_outline({"report_title": "T", "sections": "oops"}, "topic", s) is None
    assert normalize_outline({"report_title": "T", "sections": [{"objective": "no heading"}]}, "topic", s) is None
    assert normalize_outline({"report_title": "T", "sections": [None, 42]}, "topic", s) is None


def test_normalize_outline_coerces_fields_and_skips_malformed():
    s = Settings()
    raw = {
        "report_title": "Validated Title",
        "sections": [
            {"heading": "1. Intro", "objective": None, "key_points": "one point"},
            {"heading": "", "objective": "bad"},
            {"heading": "2. Core", "key_points": [1, "two"]},
            "bad section",
        ],
    }
    out = normalize_outline(raw, "topic", s)
    assert out is not None
    assert out["report_title"] == "Validated Title"
    assert len(out["sections"]) == s.min_sections
    assert out["sections"][0]["heading"] == "1. Intro"
    assert out["sections"][0]["objective"] == "Develop this section thoroughly."
    assert out["sections"][0]["key_points"] == ["one point"]
    assert out["sections"][1]["heading"] == "2. Core"
    assert out["sections"][1]["key_points"] == ["1", "two"]


def test_fallback_outline_honors_requested_section_count():
    for n in (3, 4, 5, 6, 7, 8):
        out = fallback_outline("topic", n)
        assert len(out["sections"]) == n
        assert len({s["heading"] for s in out["sections"]}) == n
    assert len(fallback_outline("topic", 1)["sections"]) == 3
    assert len(fallback_outline("topic", 20)["sections"]) == 12


def test_settings_clamps_upper_bounds_and_matches_fallback_section_cap():
    settings = Settings(
        min_sections=20,
        max_sections=100,
        target_sections=50,
        max_research_steps=100000,
        evaluator_max_revision_rounds=99,
        evaluator_max_sections_to_revise=99,
        semantic_max_claims=1000,
        section_max_parallel=99,
        section_retrieval_max_parallel=99,
        max_concurrent_runs=999,
        max_queued_runs=9999,
        max_stored_tasks=999999,
    )
    assert settings.min_sections == 12
    assert settings.max_sections == 12
    assert settings.target_sections == 12
    assert len(fallback_outline("topic", settings.target_sections)["sections"]) == 12
    assert settings.max_research_steps == 256
    assert settings.evaluator_max_revision_rounds == 8
    assert settings.evaluator_max_sections_to_revise == 12
    assert settings.semantic_max_claims == 100
    assert settings.section_max_parallel == 12
    assert settings.section_retrieval_max_parallel == 12
    assert settings.max_concurrent_runs == 64
    assert settings.max_queued_runs == 256
    assert settings.max_stored_tasks == 1000


def test_settings_normalize_revalidates_post_init_mutations():
    settings = Settings()
    settings.base_url = "  http://example.test/v1  "
    settings.model = "  CustomModel  "
    settings.max_research_steps = -5
    settings.out_dir = "  custom-out  "
    settings.normalize()
    assert settings.base_url == "http://example.test/v1"
    assert settings.model == "CustomModel"
    assert settings.max_research_steps == 1
    assert settings.out_dir == "custom-out"


def test_apply_cli_overrides_revalidates_and_clamps():
    args = build_parser().parse_args(
        [
            "topic",
            "--sections",
            "50",
            "--max-steps",
            "-1",
            "--base-url",
            "  http://1.2.3.4/v1  ",
            "--model",
            "  CustomModel  ",
            "--out",
            "  custom-out  ",
        ]
    )
    settings = _apply_cli_overrides(Settings(), args)
    assert settings.target_sections == settings.max_sections == 8
    assert settings.max_research_steps == 1
    assert settings.base_url == "http://1.2.3.4/v1"
    assert settings.model == "CustomModel"
    assert settings.out_dir == "custom-out"


def test_plan_outline_retries_with_validation_feedback():
    settings = Settings()
    settings.db_path = ""
    fake_llm = MagicMock()
    calls = []

    def fake_invoke(messages):
        calls.append(messages)
        if len(calls) == 1:
            return FakeResp("this is not valid json")
        return FakeResp(
            '{"report_title":"Retry Report","sections":['
            '{"heading":"1. Intro","objective":"o","key_points":["p"]},'
            '{"heading":"2. Body","objective":"o","key_points":["p"]},'
            '{"heading":"3. End","objective":"o","key_points":["p"]}]}',
            {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        )

    fake_llm.invoke.side_effect = fake_invoke
    with patch("report_agent.research_outline.get_llm_with_fallback", return_value=fake_llm):
        out = nodes.plan_outline_node(
            {"topic": "topic", "research_brief": "brief"}, settings
        )

    assert len(calls) == 2
    second_prompt = next(
        m.content for m in calls[1] if isinstance(m, HumanMessage)
    )
    assert "previous response could not be validated" in second_prompt
    assert out["outline"]["report_title"] == "Retry Report"
    assert len(out["outline"]["sections"]) == 3
    assert out["usage"]["total_tokens"] == 2
    assert any("attempt 1" in e for e in out["errors"])
