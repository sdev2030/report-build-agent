"""Shared hermetic test fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _clear_response_caches():
    """Keep process-wide LLM/web caches isolated between tests."""
    from report_agent.llm import clear_llm_cache
    from report_agent.tools.research import clear_web_caches

    clear_llm_cache()
    clear_web_caches()
    yield
    clear_llm_cache()
    clear_web_caches()
