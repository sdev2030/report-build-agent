"""LLM factory: every model instance in the project comes from here.

The local tensorfold-dsv41 server speaks the OpenAI protocol, so `ChatOpenAI`
with a custom `base_url` is the integration point. Swap the provider here (or
via `config.Settings`) without touching pipeline code.

If `settings.fallback_base_url` is set, connection-level failures on the
primary endpoint transparently retry against the fallback endpoint.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_openai import ChatOpenAI

from .cache import TTLResponseCache
from .config import Settings

logger = logging.getLogger(__name__)

# Process-wide cache shared by all wrappers. Configured from Settings when a
# wrapper is created; clear via clear_llm_cache() (tests do this between cases).
LLM_CACHE = TTLResponseCache(max_entries=512, ttl_s=3600)


def clear_llm_cache() -> None:
    LLM_CACHE.clear()


def _thinking_node_set(settings: Settings) -> set[str]:
    return {
        token.strip().lower()
        for token in (settings.thinking_nodes or "").split(",")
        if token.strip()
    }


def _reasoning_effort_map(settings: Settings) -> dict[str, str]:
    effort_map: dict[str, str] = {}
    for token in (settings.reasoning_efforts or "").split(","):
        if "=" not in token:
            continue
        name, effort = token.split("=", 1)
        name = name.strip().lower()
        effort = effort.strip().lower()
        if name and effort in {"none", "low", "medium", "high"}:
            effort_map[name] = effort
    return effort_map


def _resolve_reasoning_effort(
    settings: Settings,
    node: str = "",
    thinking: bool | None = None,
    reasoning_effort: str | None = None,
) -> str:
    """Resolve per-node reasoning effort (none|low|medium|high)."""
    if reasoning_effort is not None:
        effort = str(reasoning_effort).strip().lower()
        if effort in {"none", "low", "medium", "high"}:
            return effort
    if thinking is not None:
        return "high" if thinking else "none"
    configured = _reasoning_effort_map(settings)
    node_key = node.strip().lower()
    if node_key and node_key in configured:
        return configured[node_key]
    configured_nodes = _thinking_node_set(settings)
    if configured_nodes and node_key:
        return "high" if node_key in configured_nodes else "none"
    return "high" if settings.enable_thinking else "none"


def _resolve_thinking(
    settings: Settings, node: str = "", thinking: bool | None = None
) -> bool:
    """Resolve reasoning mode for one node from the reasoning-effort policy."""
    if thinking is not None:
        return bool(thinking)
    return _resolve_reasoning_effort(settings, node) != "none"


def _thinking_kwargs(
    settings: Settings,
    thinking: bool | None = None,
    reasoning_effort: str | None = None,
) -> dict:
    """Extra request body kwargs enabling/disabling reasoning mode."""
    effort = reasoning_effort
    if effort is None:
        effort = (
            "high"
            if (settings.enable_thinking if thinking is None else bool(thinking))
            else "none"
        )
    effort = str(effort).strip().lower()
    if effort not in {"none", "low", "medium", "high"}:
        effort = "none"
    effective = effort != "none"
    # DeepSeek returns reasoning separately in reasoning_content; explicit
    # reasoning_effort bounds structured nodes while research/evaluator use
    # higher effort. Verified against the local DeepSeek-V4.1 endpoint.
    return {
        "extra_body": {
            "chat_template_kwargs": {"enable_thinking": effective},
            "reasoning_effort": effort,
        }
    }


def get_llm(
    settings: Settings,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    node: str = "",
    thinking: bool | None = None,
    reasoning_effort: str | None = None,
) -> ChatOpenAI:
    """Create a ChatOpenAI client pointed at the local model endpoint."""
    effective_effort = _resolve_reasoning_effort(
        settings, node, thinking, reasoning_effort
    )
    effective_thinking = effective_effort != "none"
    kwargs = _thinking_kwargs(settings, effective_thinking, effective_effort)
    resolved_temperature = (
        settings.temperature if temperature is None else temperature
    )
    resolved_max_tokens = (
        settings.max_tokens if max_tokens is None else max_tokens
    )
    return ChatOpenAI(
        base_url=settings.base_url,
        api_key=settings.api_key or "tensorfold",
        model=settings.model,
        temperature=resolved_temperature,
        max_tokens=resolved_max_tokens,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
        **kwargs,
    )


def get_llm_with_fallback(
    settings: Settings,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    node: str = "",
    thinking: bool | None = None,
    reasoning_effort: str | None = None,
):
    """Return an LLM client that transparently falls back to a secondary endpoint.

    If ``settings.fallback_base_url`` is non-empty, the returned client will
    try the primary endpoint first and, on connection-level errors, retry on
    the fallback endpoint. Otherwise behaves identically to :func:`get_llm`.

    When ``settings.llm_cache_enabled`` is true, identical invocations (same
    node policy, model, temperature, token budget and serialized messages reuse
    the cached response). Streaming is not cached.

    This is a *per-call* failover (not sticky): every invoke() re-checks the
    primary first, so a recovering primary is picked up automatically.
    """
    effective_effort = _resolve_reasoning_effort(
        settings, node, thinking, reasoning_effort
    )
    effective_thinking = effective_effort != "none"
    resolved_temperature = (
        settings.temperature if temperature is None else temperature
    )
    resolved_max_tokens = (
        settings.max_tokens if max_tokens is None else max_tokens
    )
    primary = get_llm(
        settings,
        temperature=resolved_temperature,
        max_tokens=resolved_max_tokens,
        node=node,
        thinking=effective_thinking,
        reasoning_effort=effective_effort,
    )
    if not settings.fallback_base_url:
        if settings.llm_cache_enabled:
            return _CachedChatModel(
                primary,
                settings,
                node=node,
                thinking=effective_thinking,
                reasoning_effort=effective_effort,
                temperature=resolved_temperature,
                max_tokens=resolved_max_tokens,
            )
        return primary

    fallback = ChatOpenAI(
        base_url=settings.fallback_base_url,
        api_key=settings.fallback_api_key or settings.api_key or "tensorfold",
        model=settings.fallback_model or settings.model,
        temperature=resolved_temperature,
        max_tokens=resolved_max_tokens,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
        **_thinking_kwargs(settings, effective_thinking, effective_effort),
    )

    return _FallbackChatModel(
        primary,
        fallback,
        cache_settings=settings if settings.llm_cache_enabled else None,
        node=node,
        thinking=effective_thinking,
        reasoning_effort=effective_effort,
        temperature=resolved_temperature,
        max_tokens=resolved_max_tokens,
    )


def _serialize_for_cache(value: Any) -> Any:
    """Convert LLM inputs into a stable JSON-serializable cache representation."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {str(key): _serialize_for_cache(val) for key, val in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_serialize_for_cache(item) for item in value]
    content = getattr(value, "content", None)
    if content is not None:
        return {
            "type": getattr(value, "type", type(value).__name__),
            "content": _serialize_for_cache(content),
            "tool_calls": _serialize_for_cache(
                getattr(value, "tool_calls", None)
            ),
            "tool_call_id": getattr(value, "tool_call_id", None),
            "name": getattr(value, "name", None),
        }
    if hasattr(value, "model_dump"):
        try:
            return _serialize_for_cache(value.model_dump())
        except Exception:  # noqa: BLE001 - fall back to repr
            pass
    return repr(value)


def _cache_key(
    settings: Settings,
    *,
    node: str,
    thinking: bool,
    reasoning_effort: str = "none",
    temperature: float,
    max_tokens: int,
    inp: Any,
    kwargs: dict,
) -> str:
    payload = {
        "base_url": settings.base_url,
        "model": settings.model,
        "node": node or "",
        "thinking": bool(thinking),
        "reasoning_effort": reasoning_effort,
        "temperature": round(float(temperature), 4),
        "max_tokens": int(max_tokens),
        "input": _serialize_for_cache(inp),
        "kwargs": _serialize_for_cache(kwargs),
    }
    try:
        return json.dumps(
            payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
    except Exception:  # noqa: BLE001
        return repr(payload)


def _configure_cache(settings: Settings) -> None:
    LLM_CACHE.configure(
        max_entries=settings.llm_cache_max_entries,
        ttl_s=settings.llm_cache_ttl_s,
    )


def _invoke_one(runnable: Any, inp: Any, config: Any, kwargs: dict) -> Any:
    if config is None:
        return runnable.invoke(inp, **kwargs)
    return runnable.invoke(inp, config, **kwargs)


async def _ainvoke_one(runnable: Any, inp: Any, config: Any, kwargs: dict) -> Any:
    if config is None:
        return await runnable.ainvoke(inp, **kwargs)
    return await runnable.ainvoke(inp, config, **kwargs)


def _bind_signature(tools: Any, kwargs: dict | None = None) -> str:
    """Stable cache-key component describing bound tools and bind kwargs."""
    tool_items = tools if isinstance(tools, (list, tuple, set)) else [tools]
    names = []
    for tool in tool_items:
        names.append(
            str(getattr(tool, "name", getattr(tool, "__name__", type(tool).__name__)))
        )
    payload = {"tools": sorted(names), "bind_kwargs": _serialize_for_cache(kwargs or {})}
    try:
        return json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001
        return repr(payload)


class _CachedBoundRunnable:
    """Cache wrapper for bound tool/stream runnables (ReAct research calls).

    Caches both invoke/ainvoke responses and streamed chunk lists so repeated
    research turns with identical message histories reuse the cached model
    output while tools still execute once per agent turn.
    """

    def __init__(
        self,
        base: Any,
        settings: Settings,
        *,
        node: str = "",
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        bind_signature: str = "",
    ) -> None:
        self._base = base
        self._settings = settings
        self._node = node or ""
        self._reasoning_effort = _resolve_reasoning_effort(
            settings, node, thinking, reasoning_effort
        )
        self._thinking = self._reasoning_effort != "none"
        self._temperature = (
            settings.temperature if temperature is None else temperature
        )
        self._max_tokens = (
            settings.max_tokens if max_tokens is None else max_tokens
        )
        self._bind_signature = bind_signature
        self._cache_enabled = bool(settings.llm_cache_enabled)
        if self._cache_enabled:
            _configure_cache(settings)

    def _key(self, inp: Any, kwargs: dict) -> str:
        return _cache_key(
            self._settings,
            node=self._node,
            thinking=self._thinking,
            reasoning_effort=self._reasoning_effort,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            inp=inp,
            kwargs={
                "bind_signature": self._bind_signature,
                "call_kwargs": kwargs,
            },
        )

    def invoke(self, inp: Any, config: Any = None, **kwargs: Any) -> Any:
        key = None
        if self._cache_enabled:
            key = self._key(inp, kwargs)
            hit = LLM_CACHE.get(key)
            if hit is not None:
                return hit
        result = _invoke_one(self._base, inp, config, kwargs)
        if key is not None:
            LLM_CACHE.set(key, result)
        return result

    async def ainvoke(self, inp: Any, config: Any = None, **kwargs: Any) -> Any:
        key = None
        if self._cache_enabled:
            key = self._key(inp, kwargs)
            hit = LLM_CACHE.get(key)
            if hit is not None:
                return hit
        result = await _ainvoke_one(self._base, inp, config, kwargs)
        if key is not None:
            LLM_CACHE.set(key, result)
        return result

    def stream(self, inp: Any, config: Any = None, **kwargs: Any):
        key = None
        if self._cache_enabled:
            key = self._key(inp, kwargs)
            hit = LLM_CACHE.get(key)
            if hit is not None:
                for chunk in hit:
                    yield chunk
                return
        iterator = (
            self._base.stream(inp, config, **kwargs)
            if config is not None
            else self._base.stream(inp, **kwargs)
        )
        chunks: list[Any] = []
        for chunk in iterator:
            chunks.append(chunk)
            yield chunk
        if key is not None:
            LLM_CACHE.set(key, chunks)

    async def astream(self, inp: Any, config: Any = None, **kwargs: Any):
        key = None
        if self._cache_enabled:
            key = self._key(inp, kwargs)
            hit = LLM_CACHE.get(key)
            if hit is not None:
                for chunk in hit:
                    yield chunk
                return
        iterator = (
            self._base.astream(inp, config, **kwargs)
            if config is not None
            else self._base.astream(inp, **kwargs)
        )
        chunks: list[Any] = []
        async for chunk in iterator:
            chunks.append(chunk)
            yield chunk
        if key is not None:
            LLM_CACHE.set(key, chunks)

    def bind(self, **kwargs: Any) -> Any:
        bound = self._base.bind(**kwargs)
        return _wrap_cached_bound(
            bound,
            self._settings,
            node=self._node,
            thinking=self._thinking,
            reasoning_effort=self._reasoning_effort,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            bind_signature=_bind_signature([], kwargs),
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def _wrap_cached_bound(
    base: Any,
    settings: Settings | None,
    *,
    node: str = "",
    thinking: bool | None = None,
    reasoning_effort: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    bind_signature: str = "",
) -> Any:
    if settings is None or not settings.llm_cache_enabled:
        return base
    return _CachedBoundRunnable(
        base,
        settings,
        node=node,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
        temperature=temperature,
        max_tokens=max_tokens,
        bind_signature=bind_signature,
    )


class _CachedChatModel:
    """Cache wrapper around a plain ChatOpenAI client (invoke/ainvoke only)."""

    def __init__(
        self,
        base: Any,
        settings: Settings,
        *,
        node: str = "",
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self._base = base
        self._settings = settings
        self._node = node or ""
        self._reasoning_effort = _resolve_reasoning_effort(
            settings, node, thinking, reasoning_effort
        )
        resolved_thinking = self._reasoning_effort != "none"
        self._thinking = resolved_thinking
        self._temperature = (
            settings.temperature if temperature is None else temperature
        )
        self._max_tokens = (
            settings.max_tokens if max_tokens is None else max_tokens
        )
        self._cache_enabled = bool(settings.llm_cache_enabled)
        if self._cache_enabled:
            _configure_cache(settings)

    def _key(self, inp: Any, kwargs: dict) -> str:
        return _cache_key(
            self._settings,
            node=self._node,
            thinking=self._thinking,
            reasoning_effort=self._reasoning_effort,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            inp=inp,
            kwargs=kwargs,
        )

    def invoke(self, inp: Any, config: Any = None, **kwargs: Any) -> Any:
        key = None
        if self._cache_enabled:
            key = self._key(inp, kwargs)
            hit = LLM_CACHE.get(key)
            if hit is not None:
                return hit
        result = _invoke_one(self._base, inp, config, kwargs)
        if key is not None:
            LLM_CACHE.set(key, result)
        return result

    async def ainvoke(self, inp: Any, config: Any = None, **kwargs: Any) -> Any:
        key = None
        if self._cache_enabled:
            key = self._key(inp, kwargs)
            hit = LLM_CACHE.get(key)
            if hit is not None:
                return hit
        result = await _ainvoke_one(self._base, inp, config, kwargs)
        if key is not None:
            LLM_CACHE.set(key, result)
        return result

    def stream(self, inp: Any, config: Any = None, **kwargs: Any):
        if config is None:
            return self._base.stream(inp, **kwargs)
        return self._base.stream(inp, config, **kwargs)

    async def astream(self, inp: Any, config: Any = None, **kwargs: Any):
        if config is None:
            return self._base.astream(inp, **kwargs)
        return self._base.astream(inp, config, **kwargs)

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        bound = self._base.bind_tools(tools, **kwargs)
        return _wrap_cached_bound(
            bound,
            self._settings,
            node=self._node,
            thinking=self._thinking,
            reasoning_effort=self._reasoning_effort,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            bind_signature=_bind_signature(tools, kwargs),
        )

    def bind(self, **kwargs: Any) -> Any:
        bound = self._base.bind(**kwargs)
        return _wrap_cached_bound(
            bound,
            self._settings,
            node=self._node,
            thinking=self._thinking,
            reasoning_effort=self._reasoning_effort,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            bind_signature=_bind_signature([], kwargs),
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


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

    def __init__(
        self,
        primary: ChatOpenAI,
        fallback: ChatOpenAI,
        *,
        cache_settings: Settings | None = None,
        node: str = "",
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._cache_settings = (
            cache_settings
            if cache_settings is not None and cache_settings.llm_cache_enabled
            else None
        )
        self._node = node or ""
        effort_settings = cache_settings or Settings()
        self._reasoning_effort = _resolve_reasoning_effort(
            effort_settings, node, thinking, reasoning_effort
        )
        self._thinking = (
            bool(thinking)
            if thinking is not None
            else self._reasoning_effort != "none"
        )
        self._temperature = (
            cache_settings.temperature
            if cache_settings is not None and temperature is None
            else (temperature if temperature is not None else 0.0)
        )
        self._max_tokens = (
            cache_settings.max_tokens
            if cache_settings is not None and max_tokens is None
            else (max_tokens if max_tokens is not None else 0)
        )
        if self._cache_settings is not None:
            _configure_cache(self._cache_settings)

    def _cache_key_for(self, inp: Any, kwargs: dict) -> str:
        assert self._cache_settings is not None
        return _cache_key(
            self._cache_settings,
            node=self._node,
            thinking=self._thinking,
            reasoning_effort=self._reasoning_effort,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            inp=inp,
            kwargs=kwargs,
        )

    def _invoke_one(self, runnable: Any, inp: Any, config: Any, kwargs: dict) -> Any:
        if config is None:
            return runnable.invoke(inp, **kwargs)
        return runnable.invoke(inp, config, **kwargs)

    async def _ainvoke_one(self, runnable: Any, inp: Any, config: Any, kwargs: dict) -> Any:
        if config is None:
            return await runnable.ainvoke(inp, **kwargs)
        return await runnable.ainvoke(inp, config, **kwargs)

    def invoke(self, inp: Any, config: Any = None, **kwargs: Any) -> Any:
        key = None
        if self._cache_settings is not None:
            key = self._cache_key_for(inp, kwargs)
            hit = LLM_CACHE.get(key)
            if hit is not None:
                return hit
        result: Any
        try:
            result = self._invoke_one(self._primary, inp, config, kwargs)
        except Exception as exc:  # noqa: BLE001
            if _is_connection_error(exc):
                logger.warning(
                    "Primary LLM endpoint failed (%s); falling back to %s",
                    type(exc).__name__,
                    getattr(self._fallback, "openai_api_base", "fallback"),
                )
                result = self._invoke_one(self._fallback, inp, config, kwargs)
            else:
                raise
        if key is not None:
            LLM_CACHE.set(key, result)
        return result

    async def ainvoke(self, inp: Any, config: Any = None, **kwargs: Any) -> Any:
        key = None
        if self._cache_settings is not None:
            key = self._cache_key_for(inp, kwargs)
            hit = LLM_CACHE.get(key)
            if hit is not None:
                return hit
        result: Any
        try:
            result = await self._ainvoke_one(self._primary, inp, config, kwargs)
        except Exception as exc:  # noqa: BLE001
            if _is_connection_error(exc):
                logger.warning(
                    "Primary LLM endpoint failed (%s); falling back to %s",
                    type(exc).__name__,
                    self._fallback.openai_api_base,
                )
                result = await self._ainvoke_one(
                    self._fallback, inp, config, kwargs
                )
            else:
                raise
        if key is not None:
            LLM_CACHE.set(key, result)
        return result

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

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        """Bind tools on both clients so ReAct tool-calling keeps failover."""
        primary_bound = self._primary.bind_tools(tools, **kwargs)
        fallback_bound = self._fallback.bind_tools(tools, **kwargs)
        inner = _FallbackRunnable(primary_bound, fallback_bound)
        return _wrap_cached_bound(
            inner,
            self._cache_settings,
            node=self._node,
            thinking=self._thinking,
            reasoning_effort=self._reasoning_effort,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            bind_signature=_bind_signature(tools, kwargs),
        )

    def bind(self, **kwargs: Any) -> Any:
        primary_bound = self._primary.bind(**kwargs)
        fallback_bound = self._fallback.bind(**kwargs)
        inner = _FallbackRunnable(primary_bound, fallback_bound)
        return _wrap_cached_bound(
            inner,
            self._cache_settings,
            node=self._node,
            thinking=self._thinking,
            reasoning_effort=self._reasoning_effort,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            bind_signature=_bind_signature([], kwargs),
        )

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
