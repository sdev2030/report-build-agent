"""Research tools for the ReAct agent."""

from .research import (
    SOURCE_REGISTRY,
    make_research_tools,
    web_fetch,
    web_search,
)

__all__ = ["web_search", "web_fetch", "make_research_tools", "SOURCE_REGISTRY"]
