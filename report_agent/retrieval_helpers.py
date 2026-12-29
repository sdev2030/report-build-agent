"""Per-section retrieval helpers: source ranking and evidence packet building."""

from __future__ import annotations

import re
from datetime import datetime
from urllib.parse import urlsplit

from .citations import canonicalize_url, content_tokens, select_evidence_quotes
from .config import Settings
from .headings import strip_heading_number as _strip_heading_number
from .outline import _default_section_queries


def _section_query_list(topic: str, spec: dict, settings: Settings) -> list[str]:
    raw = spec.get("queries") or []
    if isinstance(raw, str):
        raw = [raw]
    queries = [str(q).strip()[:200] for q in raw if str(q).strip()]
    fallback = _default_section_queries(
        topic, spec.get("heading") or "", spec.get("objective") or ""
    )
    seen = {q.lower() for q in queries}
    for candidate in fallback:
        if len(queries) >= max(1, settings.section_retrieval_queries):
            break
        if candidate.lower() not in seen:
            queries.append(candidate)
            seen.add(candidate.lower())
    if not queries:
        queries = fallback
    return queries[: max(1, settings.section_retrieval_queries)]


def _section_keywords(spec: dict) -> str:
    heading = _strip_heading_number(str(spec.get("heading") or ""))
    objective = str(spec.get("objective") or "").strip()
    points = [str(p).strip() for p in (spec.get("key_points") or []) if str(p).strip()]
    return " ".join(part for part in (heading, objective, " ".join(points)) if part)


_AUTHORITATIVE_DOMAINS = {
    "arxiv.org", "nature.com", "science.org", "ieee.org", "acm.org",
    "pubmed.ncbi.nlm.nih.gov", "nih.gov", "who.int", "nasa.gov",
    "energy.gov", "iea.org", "weforum.org", "mit.edu", "stanford.edu",
    "deloitte.com", "mckinsey.com", "bcg.com", "statista.com",
    "reuters.com", "apnews.com", "bbc.com",
}


def _source_host(src: dict) -> str:
    url = str(src.get("url") or "").strip()
    if not url:
        return ""
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def source_authority_score(src: dict) -> float:
    """Heuristic authority/reliability score in [0.2, 1.0] from source domain."""
    host = _source_host(src)
    if not host:
        return 0.3
    root = host.split(".", 1)[-1] if host.count(".") > 1 else host
    if host.endswith((".gov", ".edu")) or root in ("gov", "edu"):
        return 0.95
    if host in _AUTHORITATIVE_DOMAINS or any(
        host.endswith("." + domain) or host == domain
        for domain in _AUTHORITATIVE_DOMAINS
    ):
        return 0.9
    if host.endswith(".org"):
        return 0.7
    if host.endswith(".arxiv.org") or host.startswith("arxiv."):
        return 0.9
    if host.endswith((".blog", ".medium.com", ".substack.com", ".wordpress.com")):
        return 0.4
    return 0.55


def source_freshness_score(src: dict) -> float:
    """Heuristic freshness score from publication years in source metadata."""
    text = " ".join(
        [
            str(src.get("title") or ""),
            str(src.get("url") or ""),
            str(src.get("snippet") or ""),
            str(src.get("evidence") or "")[:4000],
        ]
    )
    years = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", text)]
    if not years:
        return 0.5
    latest = max(years)
    current_year = datetime.now().year
    gap = current_year - latest
    if gap <= 1:
        return 1.0
    if gap == 2:
        return 0.8
    if gap == 3:
        return 0.65
    if gap == 4:
        return 0.45
    return 0.25


def _source_content_key(src: dict) -> str:
    """Normalized content fingerprint used to deduplicate mirrored sources."""
    evidence = re.sub(r"\s+", " ", str(src.get("evidence") or "").strip()).lower()
    if evidence:
        return "evidence:" + evidence[:900]
    snippet = re.sub(r"\s+", " ", str(src.get("snippet") or "").strip()).lower()
    if snippet:
        return "snippet:" + snippet[:400]
    title = re.sub(r"\s+", " ", str(src.get("title") or "").strip()).lower()
    url = canonicalize_url(str(src.get("url") or ""))
    return "title:" + (title[:160] or url)


def _rank_sources_for_section(spec: dict, sources: list, limit: int) -> list[tuple[float, dict]]:
    keywords = _section_keywords(spec)
    keyword_set = set(content_tokens(keywords))
    if not keyword_set:
        return []
    raw_ranked: list[tuple[float, int, dict]] = []
    for src in sources or []:
        if not isinstance(src, dict) or not src.get("url"):
            continue
        text = " ".join(
            [
                str(src.get("title") or ""),
                str(src.get("snippet") or ""),
                str(src.get("evidence") or "")[:12000],
            ]
        )
        source_tokens = set(content_tokens(text))
        overlap = len(keyword_set & source_tokens) / len(keyword_set)
        if overlap <= 0:
            continue
        read_state = str(src.get("read_state") or "discovered")
        bonus = 0.45 if read_state == "retrieved" else 0.25 if read_state == "partial" else 0.0
        authority = source_authority_score(src)
        freshness = source_freshness_score(src)
        score = overlap + bonus + 0.20 * authority + 0.15 * freshness
        raw_ranked.append((score, int(src.get("id") or 0), src))
    raw_ranked.sort(key=lambda item: (-item[0], item[1]))

    # Drop content-duplicate sources (mirrors/reprints) while preserving the
    # highest-ranked representative, then slightly penalize repeated domains
    # to encourage source independence.
    deduped: list[tuple[float, int, dict]] = []
    seen_content: set[str] = set()
    domain_counts: dict[str, int] = {}
    for score, source_id, src in raw_ranked:
        key = _source_content_key(src)
        if key in seen_content:
            continue
        seen_content.add(key)
        host = _source_host(src)
        repeat = domain_counts.get(host, 0)
        domain_counts[host] = repeat + 1
        adjusted = score - min(0.15, 0.05 * repeat)
        deduped.append((adjusted, source_id, src))
    deduped.sort(key=lambda item: (-item[0], item[1]))
    return [(score, src) for score, _, src in deduped[: max(1, int(limit))]]


def build_section_packets(
    outline_sections: list,
    brief: str,
    sources: list,
    *,
    budget: int,
    source_limit: int = 8,
    quotes_per_source: int = 3,
) -> dict:
    """Build a budgeted evidence packet for each outline section.

    Packets select section-relevant sources, attach up to
    ``quotes_per_source`` verbatim evidence passages (or snippets when only
    discovered), and include relevant brief extracts. Every packet references
    the global [S#] ids so writers can cite while drafting; packet content
    itself is deterministic and testable.
    """
    sections = list(outline_sections or [])
    budget = max(300, int(budget or 9000))
    quotes_per_source = max(1, int(quotes_per_source or 3))
    brief_lines = [
        re.sub(r"\s+", " ", line.strip())
        for line in (brief or "").splitlines()
        if line.strip()
    ]
    packets: dict[str, str] = {}
    for idx, spec in enumerate(sections):
        if not isinstance(spec, dict):
            spec = {}
        heading = str(spec.get("heading") or f"Section {idx + 1}")
        objective = str(spec.get("objective") or "Develop this section thoroughly.")
        points = [
            str(p).strip() for p in (spec.get("key_points") or []) if str(p).strip()
        ]
        keywords = _section_keywords(spec)
        keyword_set = set(content_tokens(keywords))
        lines = [
            f"## Section Evidence Packet: {heading}",
            f"Objective: {objective}",
            f"Key points: {'; '.join(points) or '(none)'}",
            "",
        ]
        used_chars = sum(len(line) + 1 for line in lines)

        ranked = _rank_sources_for_section(spec, sources, source_limit)
        evidence_blocks: list[str] = []
        snippet_blocks: list[str] = []
        for score, src in ranked:
            source_id = int(src.get("id") or 0)
            evidence = str(src.get("evidence") or "").strip()
            snippet = str(src.get("snippet") or "").strip()
            state = str(src.get("read_state") or "discovered")
            quotes = (
                select_evidence_quotes(
                    evidence, keywords, limit=quotes_per_source, min_overlap=0.15
                )
                if evidence
                else []
            )
            header = (
                f"[S{source_id}] {str(src.get('title') or src.get('url') or '')} — "
                f"{src.get('url') or ''} ({state})"
            )
            if evidence and quotes:
                entry = [header]
                for quote in quotes[:quotes_per_source]:
                    if len(quote) > 600:
                        quote = quote[:597].rstrip() + "..."
                    entry.append(f'  Quote: "{quote}"')
                evidence_blocks.append("\n".join(entry))
            elif snippet:
                snippet_blocks.append(
                    header + f'\n  Snippet: "{snippet[:300]}"'
                )

        evidence_header = (
            "Evidence-backed sources (cite inline as [S#] ONLY from these Quote entries):"
        )
        snippet_header = (
            "Discovery-only snippets (do NOT cite these ids as evidence; mark claims "
            "from them [unverified]):"
        )
        if evidence_blocks and used_chars + len(evidence_header) + 1 <= budget:
            lines.append(evidence_header)
            used_chars += len(evidence_header) + 1
            for block in evidence_blocks:
                if used_chars + len(block) + 2 > budget:
                    break
                lines.append(block)
                lines.append("")
                used_chars += len(block) + 2
        if snippet_blocks and used_chars + len(snippet_header) + 1 <= budget:
            lines.append(snippet_header)
            used_chars += len(snippet_header) + 1
            for block in snippet_blocks:
                if used_chars + len(block) + 2 > budget:
                    break
                lines.append(block)
                lines.append("")
                used_chars += len(block) + 2
        if not evidence_blocks:
            note = (
                "No retrieved-evidence sources matched this section; mark claims "
                "[unverified] unless backed by packet quotes."
            )
            if used_chars + len(note) + 1 <= budget:
                lines.append(note)
                used_chars += len(note) + 1

        relevant_lines: list[str] = []
        if keyword_set:
            scored = [
                (len(keyword_set & set(content_tokens(line))), pos, line)
                for pos, line in enumerate(brief_lines)
            ]
            scored = [item for item in scored if item[0] > 0]
            scored.sort(key=lambda item: (-item[0], item[1]))
            relevant_lines = [line for _, _, line in scored[:8]]
        else:
            relevant_lines = brief_lines[:8]
        if relevant_lines:
            lines.append(
                "Research brief context (NOT citable evidence; citations stripped; "
                "use only for orientation and do not cite ids from this section):"
            )
            for line in relevant_lines:
                clipped = re.sub(r"\[S\d+\]", "", line).strip()[:400]
                if used_chars + len(clipped) + 3 > budget:
                    break
                lines.append(f"- {clipped}")
                used_chars += len(clipped) + 3

        packet = "\n".join(lines).rstrip()
        if len(packet) > budget:
            packet = packet[:budget].rstrip()
        packets[str(idx)] = packet
    return packets
