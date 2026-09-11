"""Robust JSON extraction from LLM output.

Local models occasionally wrap JSON in code fences, add prose around it, or
leave trailing commas. `extract_json` tries the cheap parses first and falls
back to a balanced-brace scan. Returns `None` when nothing parseable is found
callers must always have a deterministic fallback ready.
"""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```(?:json|javascript)?\s*(.*?)```", re.DOTALL)


def _try_loads(text: str) -> Any | None:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None


def _balanced_scan(text: str) -> Any | None:
    """Find the first balanced `{...}` block and parse it (with repair)."""
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    chunk = text[start : i + 1]
                    for candidate in (chunk, re.sub(r",\s*([}\]])", r"\1", chunk)):
                        parsed = _try_loads(candidate)
                        if parsed is not None:
                            return parsed
                    break
        start = text.find("{", start + 1)
    return None


def extract_json(text: str) -> Any | None:
    """Parse JSON out of raw LLM text; returns dict/list or None."""
    if not text or not isinstance(text, str):
        return None

    candidates = []
    fenced = _FENCE_RE.search(text)
    if fenced:
        candidates.append(fenced.group(1))
    candidates.append(text)

    for cand in candidates:
        cand = cand.strip()
        if not cand:
            continue
        parsed = _try_loads(cand)
        if parsed is not None:
            return parsed

    return _balanced_scan(text)
