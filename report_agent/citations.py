"""Source registry and claim-level citation/evidence validation.

The research tools register every source they surface; web_search records a
source as ``discovered`` from its snippet, and web_fetch upgrades it to
``retrieved``/``partial`` with verbatim page text as evidence. The deterministic
grounding gate (:func:`verify_claims`) maps each prose sentence to its cited
sources, checks that cited sources carry fetched evidence, and looks for a
verbatim supporting quote in that evidence. No LLM judgment is required for the
gate itself, which keeps it reproducible and testable.
"""

from __future__ import annotations

import re
import threading
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .state import Source
from .text_filter import WEB_BOILERPLATE_RE


# ---------------------------------------------------------------------------
# URL canonicalization and source registry
# ---------------------------------------------------------------------------

_STATE_RANK = {"discovered": 0, "partial": 1, "unavailable": 2, "retrieved": 3}
_MAX_EVIDENCE_CHARS = 12000
_TRACKING_PARAMS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content"}


def canonicalize_url(url: str) -> str:
    """Normalize a URL for deduplication (lowercase host, drop fragment/UTM)."""
    url = (url or "").strip()
    if not url:
        return ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    path = parts.path.rstrip("/")
    query_items = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in _TRACKING_PARAMS
    ]
    query = urlencode(query_items, doseq=True)
    return urlunsplit((scheme, netloc, path, query, ""))


def _merge_read_state(current: str, incoming: str) -> str:
    current = current or "discovered"
    incoming = incoming or ""
    if incoming and _STATE_RANK.get(incoming, 0) > _STATE_RANK.get(current, 0):
        return incoming
    return current


class SourceRegistry:
    """Thread-safe, ordered, URL-deduplicated list of web sources.

    Each item carries:
      id, title, url, snippet, read_state, evidence

    ``evidence`` is verbatim text captured from a fetched page. It is what the
    claim-level grounding gate searches for supporting quotes.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: list[Source] = []
        self._urls: set[str] = set()

    @classmethod
    def from_items(cls, items: list[dict]) -> "SourceRegistry":
        """Build a registry containing an existing serialized source list."""
        registry = cls()
        for item in items or []:
            if not isinstance(item, dict) or item.get("url") is None:
                continue
            url = canonicalize_url(str(item.get("url") or ""))
            if not url:
                continue
            registry._urls.add(url)
            registry._items.append(
                {
                    "id": int(item.get("id") or len(registry._items) + 1),
                    "title": str(item.get("title") or url),
                    "url": url,
                    "snippet": str(item.get("snippet") or ""),
                    "read_state": str(item.get("read_state") or "discovered"),
                    "evidence": str(item.get("evidence") or ""),
                }
            )
        return registry

    def register(
        self,
        title: str,
        url: str,
        snippet: str = "",
        *,
        read_state: str = "discovered",
        evidence: str = "",
    ) -> int:
        """Register a source and return its stable 1-based id.

        Re-registering the same canonical URL returns the existing id and may
        upgrade read_state/evidence/title/snippet without creating duplicates.
        """
        url = canonicalize_url(url)
        if not url:
            return -1
        title = (title or url).strip()[:200] or url
        snippet = (snippet or "").strip()[:300]
        evidence = (evidence or "").strip()[:_MAX_EVIDENCE_CHARS]
        read_state = read_state or "discovered"
        with self._lock:
            if url in self._urls:
                for item in self._items:
                    if item.get("url") == url:
                        if title and (item.get("title") in ("", url) or len(title) > len(item.get("title", ""))):
                            item["title"] = title
                        if snippet and not item.get("snippet"):
                            item["snippet"] = snippet
                        item["read_state"] = _merge_read_state(
                            item.get("read_state", ""), read_state
                        )
                        if evidence and len(evidence) >= len(item.get("evidence", "")):
                            item["evidence"] = evidence
                        return int(item["id"])
            source_id = max((int(item.get("id") or 0) for item in self._items), default=0) + 1
            self._items.append(
                {
                    "id": source_id,
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                    "read_state": read_state,
                    "evidence": evidence,
                }
            )
            self._urls.add(url)
            return source_id

    def record_fetch(self, url: str, text: str, *, read_state: str = "retrieved") -> int:
        """Attach verbatim fetched page text to a source (or register it)."""
        url = canonicalize_url(url)
        if not url:
            return -1
        evidence = (text or "").strip()[:_MAX_EVIDENCE_CHARS]
        read_state = read_state or "retrieved"
        with self._lock:
            for item in self._items:
                if item.get("url") == url:
                    item["read_state"] = _merge_read_state(
                        item.get("read_state", ""), read_state
                    )
                    if evidence and len(evidence) >= len(item.get("evidence", "")):
                        item["evidence"] = evidence
                    return int(item["id"])
            source_id = max((int(item.get("id") or 0) for item in self._items), default=0) + 1
            self._items.append(
                {
                    "id": source_id,
                    "title": url,
                    "url": url,
                    "snippet": "",
                    "read_state": read_state,
                    "evidence": evidence,
                }
            )
            self._urls.add(url)
            return source_id

    def record_state(self, url: str, state: str) -> int:
        """Record an unavailable/partial/discovered state for a URL."""
        url = canonicalize_url(url)
        if not url:
            return -1
        with self._lock:
            for item in self._items:
                if item.get("url") == url:
                    item["read_state"] = _merge_read_state(
                        item.get("read_state", ""), state
                    )
                    return int(item["id"])
            self._items.append(
                {
                    "id": max((int(item.get("id") or 0) for item in self._items), default=0) + 1,
                    "title": url,
                    "url": url,
                    "snippet": "",
                    "read_state": state or "discovered",
                    "evidence": "",
                }
            )
            self._urls.add(url)
            return int(self._items[-1]["id"])

    def items(self) -> list[Source]:
        with self._lock:
            return [dict(item) for item in self._items]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._urls.clear()


# Single process-wide registry kept for backward compatibility; research_node
# uses a per-run registry so concurrent runs never share ids.
SOURCE_REGISTRY = SourceRegistry()


# ---------------------------------------------------------------------------
# Citation validation (deterministic, no LLM)
# ---------------------------------------------------------------------------

_CITATION_RE = re.compile(r"\[S(\d+)\]")
_UNVERIFIED_RE = re.compile(r"\[unverified\]", re.IGNORECASE)
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "him", "his", "i", "if", "in", "into", "is", "it", "its", "may",
    "me", "might", "more", "most", "my", "no", "not", "of", "on", "or", "our",
    "out", "over", "own", "said", "same", "she", "should", "so", "some", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "to", "too", "under", "until", "up", "very", "was", "we", "were",
    "what", "when", "where", "which", "while", "who", "whom", "why", "will",
    "with", "would", "you", "your", "also", "about", "after", "before", "between",
    "both", "but", "each", "few", "how", "other", "such", "through", "within",
    "without", "against", "because", "during", "however", "report", "reports",
    "section", "sections", "article", "source", "sources", "study", "unverified",
}


def _stem_token(token: str) -> str:
    """Crude morphological stem so paraphrase variants can overlap."""
    if len(token) <= 3:
        return token
    for suffix in (
        "ically", "isation", "ization", "ities", "ity", "ical", "ally",
        "ly", "ing", "ed", "es", "s", "e",
    ):
        if len(token) - len(suffix) >= 3 and token.endswith(suffix):
            token = token[: -len(suffix)]
            break
    return token[:4] if len(token) >= 5 else token


def validate_citations(sections: list[dict], sources: list[dict]) -> list[str]:
    """Check that every ``[S#]`` in section bodies resolves to a known source.

    Backward-compatible structural check only:
    - Orphan citation: ``[S#]`` references an id not in *sources* → error.
    - Missing citations: a section body has zero ``[S#]`` markers → warning.
    Use ``verify_claims`` for evidence/quoted-support gates.
    """
    issues: list[str] = []
    valid_ids = {s.get("id") for s in (sources or [])}

    for i, sec in enumerate(sections or []):
        body = sec.get("body") or ""
        heading = sec.get("heading", f"Section {i + 1}")
        found_ids = {int(m) for m in _CITATION_RE.findall(body)}

        orphans = found_ids - valid_ids
        if orphans:
            ids_str = ", ".join(f"[S{n}]" for n in sorted(orphans))
            issues.append(
                f"error: section '{heading}' cites {ids_str} which do not exist in the source list"
            )

        if not found_ids and body.strip():
            issues.append(
                f"warning: section '{heading}' contains no [S#] citations"
            )

    return issues


# ---------------------------------------------------------------------------
# Claim-level evidence verification
# ---------------------------------------------------------------------------

_FENCE_LINE_RE = re.compile(r"^\s*(```|~~~)")
_TABLE_LINE_RE = re.compile(r"^\s*\|")
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*+>]|\d+[.)])\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[]|\u201c|\u2018)")
_WORD_RE = re.compile(r"[a-zA-Z0-9]+")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")


def split_prose_sentences(body: str) -> list[str]:
    """Split report prose into citable sentences (4+ words).

    Headings, tables, code fences and list markers are stripped so coverage
    metrics count prose claims rather than structural markdown.
    """
    sentences: list[str] = []
    in_fence = False
    for raw_line in (body or "").splitlines():
        line = raw_line.strip()
        if _FENCE_LINE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence or not line:
            continue
        if line.startswith("#") or _TABLE_LINE_RE.match(line):
            continue
        line = _LIST_PREFIX_RE.sub("", line).strip()
        if not line:
            continue
        for part in _SENTENCE_SPLIT_RE.split(line):
            part = part.strip()
            if len(_WORD_RE.findall(part)) >= 4:
                sentences.append(part)
    return sentences


def _content_tokens(text: str) -> list[str]:
    cleaned = _CITATION_RE.sub(" ", text or "")
    cleaned = _UNVERIFIED_RE.sub(" ", cleaned)
    tokens = []
    for token in _WORD_RE.findall(cleaned.lower()):
        if len(token) <= 1 or token in _STOPWORDS:
            continue
        tokens.append(_stem_token(token))
    return tokens


def _evidence_sentences(evidence: str) -> list[str]:
    """Extract verbatim candidate quotes from fetched page text.

    Whitespace is collapsed first so sentences broken across HTML lines are
    reconstructed, and short boilerplate/navigation lines are filtered out.
    """
    candidates: list[str] = []
    seen: set[str] = set()
    normalized = re.sub(r"\s+", " ", evidence or "").strip()
    if not normalized:
        return candidates
    for part in _SENTENCE_SPLIT_RE.split(normalized):
        quote = re.sub(r"\s+", " ", part).strip()
        words = _WORD_RE.findall(quote)
        if len(words) < 4 or quote in seen:
            continue
        if WEB_BOILERPLATE_RE.match(quote.rstrip(" .!?")):
            continue
        candidates.append(quote)
        seen.add(quote)
    return candidates


def content_tokens(text: str) -> list[str]:
    """Public content-token helper shared by packet relevance and grounding."""
    return _content_tokens(text)


def select_evidence_quotes(
    text: str, keywords: str, *, limit: int = 2, min_overlap: float = 0.15
) -> list[str]:
    """Pick up to *limit* verbatim evidence sentences most relevant to keywords.

    Section keyword sets can be large (heading + objective + key points), so a
    sentence sharing several keywords may have a small raw ratio yet still be a
    strong quote.  Require at least two shared content tokens (or the requested
    overlap ratio when the keyword set is small) rather than rejecting all
    quotes for long section specs.
    """
    keyword_tokens = set(_content_tokens(keywords))
    scored: list[tuple[float, int, str]] = []
    for sentence in _evidence_sentences(text):
        if keyword_tokens:
            sentence_tokens = set(_content_tokens(sentence))
            shared = keyword_tokens & sentence_tokens
            overlap = len(shared) / len(keyword_tokens)
            if len(shared) < 2 and overlap < min_overlap:
                continue
        else:
            overlap = 0.0
        scored.append((overlap, len(_WORD_RE.findall(sentence)), sentence))
    scored.sort(key=lambda item: (-item[0], -item[1]))
    return [sentence for _, _, sentence in scored[: max(1, int(limit))]]


def find_supporting_quote(
    claim: str, evidence: str, min_overlap: float = 0.45
) -> str | None:
    """Find a verbatim evidence sentence that lexically supports *claim*.

    Deterministic grounding check (not semantic NLI): requires at least
    ``min_overlap`` of the claim's content tokens to appear in one verbatim
    evidence sentence. Numeric tokens count, so claims about figures need
    matching figures in the source text. Returns the exact quote or None.
    """
    claim_tokens = set(_content_tokens(claim))
    if not claim_tokens:
        return None
    claim_numbers = set(_NUMBER_RE.findall(claim or ""))
    evidence_numbers = set(_NUMBER_RE.findall(evidence or ""))
    best_quote: str | None = None
    best_score = 0.0
    for sentence in _evidence_sentences(evidence):
        sentence_tokens = set(_content_tokens(sentence))
        shared = claim_tokens & sentence_tokens
        ratio = len(shared) / len(claim_tokens)
        sentence_numbers = set(_NUMBER_RE.findall(sentence))
        if claim_numbers:
            # Conflicting figures absent from the whole evidence text reject the
            # candidate (guards invented statistics); figures that exist in the
            # evidence elsewhere (e.g. a publication year) get a small penalty.
            missing_unknown = claim_numbers - evidence_numbers
            if missing_unknown:
                continue
            sentence_missing = claim_numbers - sentence_numbers
            if sentence_missing:
                ratio -= 0.15 * min(1.0, len(sentence_missing) / max(1, len(claim_numbers)))
            else:
                ratio += 0.1
        if ratio >= min_overlap and ratio > best_score:
            best_quote = sentence
            best_score = ratio
    return best_quote


def claim_audit_kwargs(settings: Any) -> dict[str, Any]:
    """Map Settings fields onto verify_claims keyword arguments."""
    return {
        "min_coverage": settings.citation_min_coverage,
        "require_source_evidence": settings.require_source_evidence,
        "min_overlap": settings.evidence_min_overlap,
        "min_evidence_coverage": settings.evidence_min_coverage,
    }


def verify_claims_for_settings(
    sections: list[dict],
    sources: list[dict],
    settings: Any,
    *,
    summary: str = "",
    include_summary: bool = False,
) -> dict:
    """Run the claim audit with Settings thresholds and optional summary audit.

    When ``include_summary`` is true, the Executive Summary pseudo-section is
    appended even for an empty summary (preserving summary-validation metrics).
    Otherwise a non-empty summary is appended as the audit helper expects.
    """
    audited_sections = list(sections or [])
    raw_summary = summary or ""
    summary_text = str(raw_summary).strip()
    if include_summary:
        audited_sections.append(
            {"heading": "Executive Summary", "body": raw_summary}
        )
    elif summary_text:
        audited_sections.append(
            {"heading": "Executive Summary", "body": summary_text}
        )
    return verify_claims(audited_sections, sources, **claim_audit_kwargs(settings))


def verify_claims(
    sections: list[dict],
    sources: list[dict],
    *,
    min_coverage: float = 0.6,
    require_source_evidence: bool = True,
    min_overlap: float = 0.45,
    min_evidence_coverage: float = 0.4,
) -> dict:
    """Claim-level grounding audit over sections and the source ledger.

    Returns a dict:
      issues: list[str]
      claims: list[dict] (claim sentence, cited ids, supported flag, quotes)
      metrics: prose/cited/supported counts, coverage ratios, orphans
    """
    sources_by_id = {
        int(s.get("id")): s
        for s in (sources or [])
        if isinstance(s, dict) and s.get("id") is not None
    }
    issues: list[str] = []
    claims: list[dict] = []
    prose_total = 0
    cited_total = 0
    declared_total = 0
    supported_total = 0
    orphan_count = 0

    for sec in sections or []:
        if not isinstance(sec, dict):
            continue
        heading = str(sec.get("heading") or "Untitled section")
        body = str(sec.get("body") or "")
        sentences = split_prose_sentences(body)
        sec_cited = 0
        sec_uncited = 0
        for sentence in sentences:
            prose_total += 1
            ids = [int(m) for m in _CITATION_RE.findall(sentence)]
            if not ids:
                if _UNVERIFIED_RE.search(sentence):
                    declared_total += 1
                    claims.append(
                        {
                            "section": heading,
                            "claim": sentence,
                            "source_ids": [],
                            "supported": False,
                            "quotes": [],
                            "status": "unverified",
                        }
                    )
                else:
                    sec_uncited += 1
                    claims.append(
                        {
                            "section": heading,
                            "claim": sentence,
                            "source_ids": [],
                            "supported": False,
                            "quotes": [],
                            "status": "uncited",
                        }
                    )
                continue
            cited_total += 1
            declared_total += 1
            sec_cited += 1
            supported_for_claim = False
            quotes: list[dict] = []
            for sid in sorted(set(ids)):
                src = sources_by_id.get(sid)
                if src is None:
                    orphan_count += 1
                    issues.append(
                        f"error: section '{heading}' cites [S{sid}] which does not exist "
                        "in the source list"
                    )
                    continue
                evidence = str(src.get("evidence") or "").strip()
                snippet = str(src.get("snippet") or "").strip()
                read_state = str(src.get("read_state") or "discovered")
                if require_source_evidence and (
                    not evidence or read_state not in ("retrieved", "partial")
                ):
                    issues.append(
                        f"error: claim cites [S{sid}] without retrieved evidence in "
                        f"section '{heading}' ({read_state}): {sentence[:100]!r}"
                    )
                    continue
                evidence_text = evidence or snippet
                quote = find_supporting_quote(
                    sentence, evidence_text, min_overlap=min_overlap
                )
                if quote is None:
                    issues.append(
                        f"warning: claim cites [S{sid}] without a verbatim supporting "
                        f"quote in section '{heading}': {sentence[:100]!r}"
                    )
                else:
                    supported_for_claim = True
                    quotes.append({"source_id": sid, "quote": quote})
            if supported_for_claim:
                supported_total += 1
            claims.append(
                {
                    "section": heading,
                    "claim": sentence,
                    "source_ids": sorted(set(ids)),
                    "supported": supported_for_claim,
                    "quotes": quotes,
                    "status": "supported" if supported_for_claim else "unverified",
                }
            )
        if sentences and sec_cited == 0:
            issues.append(
                f"warning: section '{heading}' contains no [S#] citations"
            )
        elif sec_uncited:
            issues.append(
                f"warning: section '{heading}' has {sec_uncited} uncited prose sentence(s)"
            )

    citation_coverage = declared_total / prose_total if prose_total else 1.0
    evidence_coverage = supported_total / prose_total if prose_total else 0.0
    supported_cited_ratio = supported_total / cited_total if cited_total else 0.0
    if prose_total and citation_coverage < min_coverage:
        issues.append(
            f"error: citation coverage {citation_coverage:.0%} below threshold "
            f"{min_coverage:.0%}"
        )
    if prose_total and min_evidence_coverage > 0 and evidence_coverage < min_evidence_coverage:
        issues.append(
            f"error: evidence coverage {evidence_coverage:.0%} below threshold "
            f"{min_evidence_coverage:.0%} ({supported_total}/{prose_total} prose "
            "sentences supported by verbatim quotes)"
        )

    return {
        "issues": issues,
        "claims": claims,
        "metrics": {
            "prose_sentences": prose_total,
            "cited_sentences": cited_total,
            "declared_sentences": declared_total,
            "supported_sentences": supported_total,
            "uncited_sentences": prose_total - declared_total,
            "citation_coverage": round(citation_coverage, 4),
            "evidence_coverage": round(evidence_coverage, 4),
            "supported_cited_ratio": round(supported_cited_ratio, 4),
            "orphan_citations": orphan_count,
        },
    }
