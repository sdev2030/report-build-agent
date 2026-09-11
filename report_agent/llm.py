"""LLM factory: every model instance in the project comes from here.

The local SGLang server speaks the OpenAI protocol, so `ChatOpenAI` with a
custom `base_url` is the integration point. Swap the provider here (or via
`config.Settings`) without touching pipeline code.
"""

from __future__ import annotations

from typing import Any

from langchain_openai import ChatOpenAI

from .config import Settings


def get_llm(
    settings: Settings,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> ChatOpenAI:
    """Create a ChatOpenAI client pointed at the local SGLang endpoint."""
    kwargs: dict = {}
    if not settings.enable_thinking:
        # Suppress Qwen3 thinking mode: on this deployment the chain-of-thought
        # would otherwise leak into `content` and corrupt structured output.
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    return ChatOpenAI(
        base_url=settings.base_url,
        api_key=settings.api_key or "sglang",
        model=settings.model,
        temperature=settings.temperature if temperature is None else temperature,
        max_tokens=max_tokens or settings.max_tokens,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
        **kwargs,
    )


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
