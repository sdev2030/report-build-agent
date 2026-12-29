"""Section-writing text helpers: fencing, heading cleanup, fallback scaffold."""

from __future__ import annotations

import re

from .headings import normalize_heading_text as _normalize_heading_text

_FENCE_RE = re.compile(r"^```[a-zA-Z0-9]*\s*\n(.*)\n?```\s*$", re.DOTALL)
_HEADING_LINE_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def _strip_code_fences(text: str) -> str:
    m = _FENCE_RE.match(text.strip())
    return m.group(1) if m else text


def _strip_leading_section_heading(body: str, heading: str) -> str:
    """Remove a duplicated leading heading line from a generated section body.

    Models occasionally repeat the section heading (sometimes as an H2/H3
    line) despite instructions not to. Rendering adds its own ``## heading``,
    so strip a matching leading heading deterministically.
    """
    lines = (body or "").strip().splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        return ""
    match = _HEADING_LINE_RE.match(lines[0].strip())
    if match and heading:
        title_norm = _normalize_heading_text(match.group(2))
        heading_norm = _normalize_heading_text(heading)
        if heading_norm and (
            title_norm == heading_norm
            or title_norm.endswith(heading_norm)
            or title_norm.startswith(heading_norm)
            or heading_norm in title_norm
            or title_norm in heading_norm
        ):
            lines = lines[1:]
            while lines and not lines[0].strip():
                lines.pop(0)
            return "\n".join(lines).strip()
    return "\n".join(lines).strip()


def _clean_section_body(text: str, heading: str) -> str:
    """Strip fences and any duplicated leading section heading."""
    cleaned = _strip_code_fences(text).strip()
    return _strip_leading_section_heading(cleaned, heading)


def fallback_section_body(spec: dict) -> str:
    points = [str(p) for p in (spec.get("key_points") or [])]
    lines = [
        "This section covers the planned objective below. The drafting model was "
        "unavailable or returned an unusable draft, so this scaffold from the "
        "outline should be reviewed or regenerated.",
        "",
        "**Planned key points:**",
        "",
    ]
    lines += [f"- {p}" for p in points] or ["- (none recorded)"]
    return "\n".join(lines)
