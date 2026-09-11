"""Source registry: deduplicates web sources and assigns stable `[S#]` ids.

The research tools register every source they surface; the ReAct agent sees
the ids in tool observations and reuses them as inline citations in the brief.
The registry is cleared at the start of each report run.
"""

from __future__ import annotations

import threading

from .state import Source


class SourceRegistry:
    """Thread-safe, ordered, URL-deduplicated list of web sources."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: list[Source] = []
        self._urls: set[str] = set()

    def register(self, title: str, url: str, snippet: str = "") -> int:
        """Register a source and return its stable 1-based id."""
        url = (url or "").strip()
        if not url:
            return -1
        with self._lock:
            if url in self._urls:
                for item in self._items:
                    if item.get("url") == url:
                        return item["id"]
            source_id = len(self._items) + 1
            self._items.append(
                {
                    "id": source_id,
                    "title": (title or url).strip()[:200],
                    "url": url,
                    "snippet": (snippet or "").strip()[:300],
                }
            )
            self._urls.add(url)
            return source_id

    def items(self) -> list[Source]:
        with self._lock:
            return [dict(item) for item in self._items]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._urls.clear()


# Single process-wide registry; `research_node` clears it at the start of a run.
SOURCE_REGISTRY = SourceRegistry()
