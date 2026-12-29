"""Shared test helpers."""

from __future__ import annotations

from report_agent.config import Settings


def settings_factory(**overrides) -> Settings:
    """Hermetic Settings instance with persistence disabled by default."""
    settings = Settings()
    settings.db_path = ""
    for key, value in overrides.items():
        setattr(settings, key, value)
    return settings
