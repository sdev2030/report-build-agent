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


def _thinking_kwargs(settings: Settings) -> dict:
    """Extra request body kwargs to disable reasoning mode when requested."""
    if settings.enable_thinking:
        return {}
    # Suppress reasoning mode so structured generation stays clean and fast.
    # Verified against the local DeepSeek-V4.1 endpoint.
    return {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}


def get_llm(
    settings: Settings,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> ChatOpenAI:
    """Create a ChatOpenAI client pointed at the local model endpoint."""
    kwargs = _thinking_kwargs(settings)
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
        **_thinking_kwargs(settings),
    )

    return _FallbackChatModel(primary, fallback)


class _FallbackRunnable:
    """Wrap a primary/fallback runnable pair with transparent failover.

    Used for bound tool-calling models returned by ``bind_tools`` so fallback
    applies to ReAct research turns as well as plain chat calls.
    """

    def __init__(self, primary: Any, fallback: Any) -> None:
        self._primary = primary
        self._fallback = fallback

    def _invoke_one(self, runnable: Any, inp: Any, config: Any, kwargs: dict) -> Any:
        if config is None:
            return runnable.invoke(inp, **kwargs)
        return runnable.invoke(inp, config, **kwargs)

    async def _ainvoke_one(self, runnable: Any, inp: Any, config: Any, kwargs: dict) -> Any:
        if config is None:
            return await runnable.ainvoke(inp, **kwargs)
        return await runnable.ainvoke(inp, config, **kwargs)

    def invoke(self, inp: Any, config: Any = None, **kwargs: Any) -> Any:
        try:
            return self._invoke_one(self._primary, inp, config, kwargs)
        except Exception as exc:  # noqa: BLE001
            if _is_connection_error(exc):
                logger.warning(
                    "Primary LLM endpoint failed (%s); falling back to %s",
                    type(exc).__name__,
                    getattr(self._fallback, "openai_api_base", "fallback"),
                )
                return self._invoke_one(self._fallback, inp, config, kwargs)
            raise

    async def ainvoke(self, inp: Any, config: Any = None, **kwargs: Any) -> Any:
        try:
            return await self._ainvoke_one(self._primary, inp, config, kwargs)
        except Exception as exc:  # noqa: BLE001
            if _is_connection_error(exc):
                logger.warning(
                    "Primary LLM endpoint failed (%s); falling back to %s",
                    type(exc).__name__,
                    getattr(self._fallback, "openai_api_base", "fallback"),
                )
                return await self._ainvoke_one(self._fallback, inp, config, kwargs)
            raise

    def stream(self, inp: Any, config: Any = None, **kwargs: Any):
        emitted = False
        try:
            iterator = self._primary.stream(inp, config, **kwargs) if config is not None else self._primary.stream(inp, **kwargs)
            for chunk in iterator:
                emitted = True
                yield chunk
        except Exception as exc:  # noqa: BLE001
            if emitted or not _is_connection_error(exc):
                raise
            logger.warning(
                "Primary LLM stream failed (%s); falling back to %s",
                type(exc).__name__,
                getattr(self._fallback, "openai_api_base", "fallback"),
            )
            iterator = self._fallback.stream(inp, config, **kwargs) if config is not None else self._fallback.stream(inp, **kwargs)
            yield from iterator

    async def astream(self, inp: Any, config: Any = None, **kwargs: Any):
        emitted = False
        try:
            iterator = self._primary.astream(inp, config, **kwargs) if config is not None else self._primary.astream(inp, **kwargs)
            async for chunk in iterator:
                emitted = True
                yield chunk
        except Exception as exc:  # noqa: BLE001
            if emitted or not _is_connection_error(exc):
                raise
            logger.warning(
                "Primary LLM stream failed (%s); falling back to %s",
                type(exc).__name__,
                getattr(self._fallback, "openai_api_base", "fallback"),
            )
            iterator = self._fallback.astream(inp, config, **kwargs) if config is not None else self._fallback.astream(inp, **kwargs)
            async for chunk in iterator:
                yield chunk

    def bind(self, **kwargs: Any) -> "_FallbackRunnable":
        primary_bound = self._primary.bind(**kwargs)
        fallback_bound = self._fallback.bind(**kwargs)
        return _FallbackRunnable(primary_bound, fallback_bound)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._primary, name)


class _FallbackChatModel:
    """Transparent wrapper that retries on the fallback endpoint on transient
    connection/server errors for invoke, ainvoke, stream, astream, and
    tool-bound runnables.
    """

    def __init__(self, primary: ChatOpenAI, fallback: ChatOpenAI) -> None:
        self._primary = primary
        self._fallback = fallback

    def _invoke_one(self, runnable: Any, inp: Any, config: Any, kwargs: dict) -> Any:
        if config is None:
            return runnable.invoke(inp, **kwargs)
        return runnable.invoke(inp, config, **kwargs)

    async def _ainvoke_one(self, runnable: Any, inp: Any, config: Any, kwargs: dict) -> Any:
        if config is None:
            return await runnable.ainvoke(inp, **kwargs)
        return await runnable.ainvoke(inp, config, **kwargs)

    def invoke(self, inp: Any, config: Any = None, **kwargs: Any) -> Any:
        try:
            return self._invoke_one(self._primary, inp, config, kwargs)
        except Exception as exc:  # noqa: BLE001
            if _is_connection_error(exc):
                logger.warning(
                    "Primary LLM endpoint failed (%s); falling back to %s",
                    type(exc).__name__,
                    self._fallback.openai_api_base,
                )
                return self._invoke_one(self._fallback, inp, config, kwargs)
            raise

    async def ainvoke(self, inp: Any, config: Any = None, **kwargs: Any) -> Any:
        try:
            return await self._ainvoke_one(self._primary, inp, config, kwargs)
        except Exception as exc:  # noqa: BLE001
            if _is_connection_error(exc):
                logger.warning(
                    "Primary LLM endpoint failed (%s); falling back to %s",
                    type(exc).__name__,
                    self._fallback.openai_api_base,
                )
                return await self._ainvoke_one(self._fallback, inp, config, kwargs)
            raise

    def stream(self, inp: Any, config: Any = None, **kwargs: Any):
        emitted = False
        try:
            iterator = self._primary.stream(inp, config, **kwargs) if config is not None else self._primary.stream(inp, **kwargs)
            for chunk in iterator:
                emitted = True
                yield chunk
        except Exception as exc:  # noqa: BLE001
            if emitted or not _is_connection_error(exc):
                raise
            logger.warning(
                "Primary LLM stream failed (%s); falling back to %s",
                type(exc).__name__,
                self._fallback.openai_api_base,
            )
            iterator = self._fallback.stream(inp, config, **kwargs) if config is not None else self._fallback.stream(inp, **kwargs)
            yield from iterator

    async def astream(self, inp: Any, config: Any = None, **kwargs: Any):
        emitted = False
        try:
            iterator = self._primary.astream(inp, config, **kwargs) if config is not None else self._primary.astream(inp, **kwargs)
            async for chunk in iterator:
                emitted = True
                yield chunk
        except Exception as exc:  # noqa: BLE001
            if emitted or not _is_connection_error(exc):
                raise
            logger.warning(
                "Primary LLM stream failed (%s); falling back to %s",
                type(exc).__name__,
                self._fallback.openai_api_base,
            )
            iterator = self._fallback.astream(inp, config, **kwargs) if config is not None else self._fallback.astream(inp, **kwargs)
            async for chunk in iterator:
                yield chunk

    def bind_tools(self, tools: Any, **kwargs: Any) -> _FallbackRunnable:
        """Bind tools on both clients so ReAct tool-calling keeps failover."""
        primary_bound = self._primary.bind_tools(tools, **kwargs)
        fallback_bound = self._fallback.bind_tools(tools, **kwargs)
        return _FallbackRunnable(primary_bound, fallback_bound)

    def bind(self, **kwargs: Any) -> _FallbackRunnable:
        primary_bound = self._primary.bind(**kwargs)
        fallback_bound = self._fallback.bind(**kwargs)
        return _FallbackRunnable(primary_bound, fallback_bound)

    # Forward attribute access for anything else.
    def __getattr__(self, name: str) -> Any:
        return getattr(self._primary, name)


def _is_connection_error(exc: BaseException) -> bool:
    """Return True if the exception indicates a transient network/server failure."""
    connection_markers = (
        "ConnectionError",
        "ConnectError",
        "APITimeoutError",
        "APIConnectionError",
        "ConnectTimeout",
        "ReadTimeout",
        "RemoteProtocolError",
        "TimeoutError",
        "RateLimitError",
        "ServiceUnavailableError",
        "InternalServerError",
    )
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if any(marker in type(cur).__name__ for marker in connection_markers):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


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
