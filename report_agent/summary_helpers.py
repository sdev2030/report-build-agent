"""Executive-summary helpers: salient sentence selection and digest building."""

from __future__ import annotations

import re
from typing import Any

from .citations import content_tokens, split_prose_sentences


def _select_salient_sentences(body: str, keywords: str, max_chars: int) -> str:
    """Select salient sentences from the *full* body within a char budget.

    Unlike head/tail sampling, this preserves claims across the whole section
    by ranking sentences on keyword overlap, inline citations, and concrete
    numbers. Sentence order is restored after selection.
    """
    body = (body or "").strip()
    max_chars = max(1, int(max_chars or 1))
    if len(body) <= max_chars:
        return body
    sentences = split_prose_sentences(body)
    if not sentences:
        return body[:max_chars]
    keyword_tokens = set(content_tokens(keywords))
    scored: list[tuple[float, int, str]] = []
    for pos, sentence in enumerate(sentences):
        sentence_tokens = set(content_tokens(sentence))
        overlap = (
            len(keyword_tokens & sentence_tokens) / len(keyword_tokens)
            if keyword_tokens
            else 0.0
        )
        citations = len(re.findall(r"\[S\d+\]", sentence))
        numbers = len(re.findall(r"\b\d+(?:[.,]\d+)?\b", sentence))
        score = (
            3.0 * overlap
            + min(citations, 3) * 1.0
            + min(numbers, 3) * 0.5
            + (0.2 if pos == 0 else 0.0)
        )
        scored.append((score, pos, sentence))
    scored.sort(key=lambda item: (-item[0], item[1]))
    selected: list[tuple[int, str]] = []
    used = 0
    for score, pos, sentence in scored:
        sentence = sentence.strip()
        if not sentence:
            continue
        block_len = len(sentence) + (1 if used else 0)
        if used + block_len > max_chars:
            continue
        selected.append((pos, sentence))
        used += block_len
    if not selected:
        shortest = min(sentences, key=len)
        return shortest[:max_chars]
    selected.sort(key=lambda item: item[0])
    return " ".join(sentence for _, sentence in selected)[:max_chars]


def _build_summary_digest(sections: list, outline: Any, budget: int) -> str:
    """Build a structured section digest covering the full report.

    Each section contributes heading/objective/key points plus either the full
    body (when it fits its budget) or salient sentences selected across the
    entire body. No section is reduced to only its opening/closing lines.
    """
    sections = list(sections or [])
    budget = max(400, int(budget or 12000))
    if not sections:
        return ""
    specs_by_idx = {
        i: spec for i, spec in enumerate(outline.get("sections") or []) if isinstance(spec, dict)
    }
    separators = 2 * (len(sections) - 1)
    available = max(len(sections), budget - separators)
    per_section = max(1, available // len(sections))
    parts: list[str] = []
    for pos, sec in enumerate(sections):
        idx = sec.get("index")
        spec: dict = specs_by_idx.get(idx) or {} if isinstance(idx, int) else {}
        heading = str(sec.get("heading") or (spec.get("heading") if spec else f"Section {pos + 1}"))
        objective = str(spec.get("objective") or "").strip()
        key_points = [
            str(p).strip() for p in (spec.get("key_points") or []) if str(p).strip()
        ]
        header = str(f"## {heading}")
        if objective:
            header += f"\nObjective: {objective}"
        if key_points:
            header += "\nKey points: " + "; ".join(key_points[:5])
        header_budget = max(1, min(len(header), int(per_section * 0.6)))
        header = header[:header_budget].rstrip()
        body_budget = max(0, per_section - len(header) - 1)
        keywords = " ".join([heading, objective, " ".join(key_points)])
        body_text = (
            _select_salient_sentences(
                sec.get("body") or "", keywords, body_budget
            )
            if body_budget > 0
            else ""
        )
        parts.append(header + (f"\n{body_text}" if body_text else ""))
    digest = "\n\n".join(parts)
    return digest[:budget]


def _deterministic_summary_fallback(
    sections: list, outline: Any, max_chars: int = 900
) -> str:
    """Fallback summary assembled from salient sentences of every section."""
    sections = list(sections or [])
    max_chars = max(120, int(max_chars or 900))
    if not sections:
        return ""
    specs_by_idx = {
        i: spec for i, spec in enumerate(outline.get("sections") or []) if isinstance(spec, dict)
    }
    per_section = max(80, max_chars // len(sections))
    parts: list[str] = []
    for pos, sec in enumerate(sections):
        idx = sec.get("index")
        spec: dict = specs_by_idx.get(idx) or {} if isinstance(idx, int) else {}
        heading = str(sec.get("heading") or (spec.get("heading") if spec else f"Section {pos + 1}"))
        keywords = " ".join(
            [
                heading,
                str(spec.get("objective") or ""),
                " ".join(str(p) for p in (spec.get("key_points") or [])),
            ]
        )
        excerpt = _select_salient_sentences(
            sec.get("body") or "", keywords, per_section
        )
        if excerpt:
            parts.append(excerpt)
    fallback = " ".join(parts).strip()
    return fallback[:max_chars]
