"""Hermetic settings-snapshot serialization tests."""

from __future__ import annotations

from dataclasses import fields

from report_agent.config import Settings
from report_agent.compile_persist import _settings_snapshot


def test_settings_snapshot_covers_all_non_secret_fields():
    settings = Settings()
    snapshot = _settings_snapshot(settings)
    expected = {field.name for field in fields(Settings)} - {
        "api_key",
        "fallback_api_key",
        "api_token",
    }
    assert set(snapshot) == expected


def test_settings_snapshot_excludes_secrets_and_includes_reproducibility_knobs():
    settings = Settings(
        api_key="secret-primary",
        fallback_api_key="secret-fallback",
        api_token="secret-api",
    )
    snapshot = _settings_snapshot(settings)
    assert "api_key" not in snapshot
    assert "fallback_api_key" not in snapshot
    assert "api_token" not in snapshot
    for knob in (
        "llm_timeout_s",
        "llm_max_retries",
        "llm_cache_ttl_s",
        "web_cache_ttl_s",
        "max_research_steps",
        "brief_char_budget",
        "also_html",
        "interactive_review",
    ):
        assert knob in snapshot
