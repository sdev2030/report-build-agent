"""Shared heading normalization and anchor helpers."""

from __future__ import annotations

import re

_HEADING_NUMBER_RE = re.compile(r"^\s*\d+[.)]\s*")


def strip_heading_number(heading: str) -> str:
    """Remove a leading numbered prefix such as '1.' or '2)'."""
    return _HEADING_NUMBER_RE.sub("", (heading or "").strip()).strip()


def normalize_heading_text(text: str) -> str:
    """Lowercase and collapse punctuation for heading comparisons."""
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def heading_group_key(heading: str) -> str:
    """Normalized heading key used for duplicate-heading metrics."""
    return str(heading or "").strip().lower().lstrip("0123456789.) ")


def heading_anchor(heading: str) -> str:
    """GitHub-style anchor for a heading (matches rendered markdown)."""
    anchor = heading.strip().lower()
    anchor = re.sub(r"[^\w\s-]", "", anchor)
    anchor = re.sub(r"\s+", "-", anchor.strip())
    return anchor


def dedupe_anchors(anchors: list[str]) -> list[str]:
    """Apply GitHub-style -1/-2 suffixes to duplicate heading anchors."""
    seen: dict[str, int] = {}
    result: list[str] = []
    for anchor in anchors:
        count = seen.get(anchor, 0)
        result.append(anchor if count == 0 else f"{anchor}-{count}")
        seen[anchor] = count + 1
    return result
