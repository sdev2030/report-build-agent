"""Shared concern-module infrastructure helpers for report pipeline nodes."""

from __future__ import annotations

import time
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage

from .config import Settings
from .llm import content_text
from .state import ReportState
from .usage import add_usage as _add_usage, usage_of as _usage_of


def _say(msg: str) -> None:
    print(f"    {msg}", flush=True)


def _note(errors: list, msg: str) -> None:
    """Append an error to state and surface it on the console immediately."""
    errors.append(msg)
    _say(f"note: {msg}")


def _run_budget_status(
    state: ReportState, settings: Settings
) -> tuple[list[str], int, float]:
    """Return (exceeded_reasons, total_tokens, elapsed_s) for run guards."""
    reasons: list[str] = []
    usage = state.get("usage") or {}
    total_tokens = int(usage.get("total_tokens") or 0)
    if settings.run_token_budget > 0 and total_tokens >= settings.run_token_budget:
        reasons.append(
            f"run token budget exceeded ({total_tokens:,} >= "
            f"{settings.run_token_budget:,} tokens)"
        )
    elapsed = 0.0
    started = float(state.get("run_started_at") or 0.0)
    if started > 0:
        elapsed = max(0.0, time.time() - started)
        if settings.run_deadline_s > 0 and elapsed >= settings.run_deadline_s:
            reasons.append(
                f"run deadline exceeded ({elapsed:.0f}s >= {settings.run_deadline_s}s)"
            )
    return reasons, total_tokens, elapsed


def ordered_sections(state: ReportState) -> list:
    """Return sections ordered by outline index."""
    from .report import order_sections

    return order_sections(state.get("sections") or [])


def revision_rounds(state: ReportState) -> int:
    """Return the current bounded revision round count."""
    return int(state.get("revision_rounds") or 0)


def brief_excerpt(state: ReportState, settings: Settings) -> str:
    """Return the research brief truncated to the configured budget."""
    return (state.get("research_brief") or "")[: settings.brief_char_budget]


def make_node_llm(
    factory: Callable[..., Any],
    settings: Settings,
    *,
    node: str,
    max_tokens: int,
    temperature: float | None = None,
) -> Any:
    """Create a node LLM client through the owning concern module's factory."""
    if temperature is None:
        return factory(settings, max_tokens=max_tokens, node=node)
    return factory(
        settings, temperature=temperature, max_tokens=max_tokens, node=node
    )


def invoke_chat(
    llm: Any,
    system_prompt: str,
    human_prompt: str,
    *,
    usage: dict | None = None,
) -> str:
    """Invoke an LLM chat pair, accumulate usage when provided, and return text."""
    resp = llm.invoke(
        [SystemMessage(system_prompt), HumanMessage(human_prompt)]
    )
    if usage is not None:
        _add_usage(usage, _usage_of(resp))
    return content_text(resp)
