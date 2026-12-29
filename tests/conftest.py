"""Shared hermetic test fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _clear_response_caches(monkeypatch):
    """Keep process-wide LLM/web caches isolated between tests and disable
    optional LLM semantic verification by default so the suite stays hermetic.
    """
    from report_agent.llm import clear_llm_cache
    from report_agent.tools.research import clear_web_caches

    monkeypatch.setenv("REPORT_ENABLE_SEMANTIC_VERIFICATION", "false")
    clear_llm_cache()
    clear_web_caches()
    yield
    clear_llm_cache()
    clear_web_caches()
