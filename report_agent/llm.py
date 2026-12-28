"""LLM factory: every model instance in the project comes from here.

The local tensorfold-dsv41 server speaks the OpenAI protocol, so `ChatOpenAI`
with a custom `base_url` is the integration point. Swap the provider here (or
via `config.Settings`) without touching pipeline code.

If `settings.fallback_base_url` is set, connection-level failures on the
primary endpoint transparently retry against the fallback endpoint.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_openai import ChatOpenAI

from .config import Settings

logger = logging.getLogger(__name__)


def get_llm(
    settings: Settings,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> ChatOpenAI:
    """Create a ChatOpenAI client pointed at the local model endpoint."""
    kwargs: dict = {}
    if not settings.enable_thinking:
        # Suppress reasoning mode so structured generation stays clean and
        # fast. Verified against the local DeepSeek-V4.1 endpoint.
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    return ChatOpenAI(
        base_url=settings.base_url,
        api_key=settings.api_key or "tensorfold",
        model=settings.model,
        temperature=settings.temperature if temperature is None else temperature,
        max_tokens=max_tokens or settings.max_tokens,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
        **kwargs,
    )


def get_llm_with_fallback(
    settings: Settings,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> ChatOpenAI:
    """Return an LLM client that transparently falls back to a secondary endpoint.

    If ``settings.fallback_base_url`` is non-empty, the returned client will
    try the primary endpoint first and, on connection-level errors, retry on
    the fallback endpoint. Otherwise behaves identically to :func:`get_llm`.

    This is a *per-call* failover (not sticky): every invoke() re-checks the
    primary first, so a recovering primary is picked up automatically.
    """
    primary = get_llm(settings, temperature=temperature, max_tokens=max_tokens)
    if not settings.fallback_base_url:
        return primary

    fallback = ChatOpenAI(
        base_url=settings.fallback_base_url,
        api_key=settings.fallback_api_key or settings.api_key or "tensorfold",
        model=settings.fallback_model or settings.model,
        temperature=settings.temperature if temperature is None else temperature,
        max_tokens=max_tokens or settings.max_tokens,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )
    if not settings.enable_thinking:
        fallback.extra_body = {"chat_template_kwargs": {"enable_thinking": False}}

    return _FallbackChatModel(primary, fallback)


class _FallbackChatModel:
    """Transparent wrapper that retries on the fallback endpoint on connection errors."""

    def __init__(self, primary: ChatOpenAI, fallback: ChatOpenAI) -> None:
        self._primary = primary
        self._fallback = fallback

    def invoke(self, messages: Any, **kwargs: Any) -> Any:
        try:
            return self._primary.invoke(messages, **kwargs)
        except Exception as exc:
            if _is_connection_error(exc):
                logger.warning(
                    "Primary LLM endpoint failed (%s); falling back to %s",
                    type(exc).__name__, self._fallback.openai_api_base,
                )
                return self._fallback.invoke(messages, **kwargs)
            raise

    # Forward attribute access for anything else (e.g. .bind_tools)
    def __getattr__(self, name: str) -> Any:
        return getattr(self._primary, name)


def _is_connection_error(exc: BaseException) -> bool:
    """Return True if the exception indicates a network/connection failure."""
    # openai.APIConnectionError, openai.APITimeoutError, requests.exceptions.ConnectionError, etc.
    exc_name = type(exc).__name__
    connection_markers = (
        "ConnectionError",
        "APITimeoutError",
        "APIConnectionError",
        "ConnectTimeout",
        "ReadTimeout",
        "ConnectionError",
    )
    return any(marker in exc_name for marker in connection_markers)


def content_text(message: Any) -> str:
    """Normalize an LLM response content field (str or content-block list)."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content)
