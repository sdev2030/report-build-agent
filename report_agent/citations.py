"""Source registry and citation validation.

The research tools register every source they surface; the ReAct agent sees
the ids in tool observations and reuses them as inline citations in the brief.
The registry is cleared at the start of each report run.
"""

from __future__ import annotations

import re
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


# ---------------------------------------------------------------------------
# Citation validation (deterministic, no LLM)
# ---------------------------------------------------------------------------

_CITATION_RE = re.compile(r"\[S(\d+)\]")


def validate_citations(sections: list[dict], sources: list[dict]) -> list[str]:
    """Check that every ``[S#]`` in section bodies resolves to a known source.

    Returns a list of human-readable issue strings (empty = clean).
    - Orphan citation: ``[S#]`` references an id not in *sources* → error.
    - Missing citations: a section body has zero ``[S#]`` markers → warning.
    """
    issues: list[str] = []
    valid_ids = {s.get("id") for s in (sources or [])}

    for i, sec in enumerate(sections or []):
        body = sec.get("body") or ""
        heading = sec.get("heading", f"Section {i + 1}")
        found_ids = {int(m) for m in _CITATION_RE.findall(body)}

        # Orphan citations (referenced but not in registry)
        orphans = found_ids - valid_ids
        if orphans:
            ids_str = ", ".join(f"[S{n}]" for n in sorted(orphans))
            issues.append(
                f"error: section '{heading}' cites {ids_str} which do not exist in the source list"
            )

        # Missing citations (warning, not fatal)
        if not found_ids and body.strip():
            issues.append(
                f"warning: section '{heading}' contains no [S#] citations"
            )

    return issues
