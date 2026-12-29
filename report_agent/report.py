"""Report rendering and persistence.

Deterministic (no LLM calls): assembles the final document from state,
writes Markdown, and optionally renders HTML.
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from .config import Settings
from .state import ReportState


def slugify(text: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].rstrip("-") or "report"


def order_sections(sections: list) -> list:
    """Restore outline order for sections written by parallel fan-out.

    Each section carries its outline `index`; sections without one sort to the
    end in arrival order. Stable sort, so equal keys keep their relative order.
    """

    def key(s: dict):
        idx = s.get("index")
        return (0, idx) if isinstance(idx, int) else (1, 0)

    return sorted(sections or [], key=key)


def heading_anchor(heading: str) -> str:
    """GitHub-style anchor for a heading (matches the rendered markdown)."""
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


def _md_link(text: str, url: str) -> str:
    """Inline Markdown link; plain text when there is no usable URL.

    Escapes link-text characters that would break ``[text](url)`` syntax and
    wraps URLs containing parentheses/whitespace in ``< >``.
    """
    url = (url or "").strip()
    text = (text or "").strip() or url
    if not url:
        return text
    text = text.replace("[", "\\[").replace("]", "\\]")
    if re.search(r"[()\s]", url):
        url = f"<{url}>"
    return f"[{text}]({url})"


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def render_markdown(state: ReportState, settings: Settings) -> str:
    topic = state.get("topic", "")
    sections = order_sections(state.get("sections") or [])
    summary = (state.get("summary") or "").strip()
    sources = state.get("sources") or []
    errors = state.get("errors") or []
    now = datetime.now()

    lines: list[str] = [f"# {report_title(state, settings)}", ""]
    lines += [
        f"*Topic:* {topic}",
        f"*Generated:* {now:%Y-%m-%d %H:%M}",
        f"*Generator:* Report Agent — LangGraph ReAct pipeline, model `{settings.model}`",
        "",
    ]

    if summary:
        lines += ["## Executive Summary", "", summary, ""]

    if sections:
        lines += ["## Table of Contents", ""]
        anchors = dedupe_anchors(
            [heading_anchor(s.get("heading", "")) for s in sections]
        )
        lines += [
            f"- [{s.get('heading', '')}](#{anchor})"
            for s, anchor in zip(sections, anchors)
        ]
        lines.append("")

    for s in sections:
        heading = s.get("heading", "")
        body = (s.get("body") or "").strip()
        lines += [f"## {heading}", "", body, ""]

    if sources:
        lines += ["## References", ""]
        lines += [
            f"{src.get('id', i)}. "
            f"{_md_link(src.get('title', ''), src.get('url', ''))}"
            for i, src in enumerate(sources, start=1)
        ]
        lines.append("")

    if errors:
        lines += ["---", "", "*Data quality notes:*", ""]
        lines += [f"- {e}" for e in errors]
        lines.append("")

    lines += [
        "---",
        f"*Report generated automatically by the Report Generation Agent on {now:%B %d, %Y}.*",
    ]
    usage = state.get("usage") or {}
    total_tokens = usage.get("total_tokens", 0)
    if total_tokens > 0:
        lines.append(
            f"*LLM usage: {usage.get('prompt_tokens', 0):,} prompt + "
            f"{usage.get('completion_tokens', 0):,} completion = "
            f"{total_tokens:,} total tokens*"
        )
    evaluation = state.get("report_evaluation") or {}
    if evaluation.get("enabled"):
        score = float(evaluation.get("score", 0.0) or 0.0)
        min_score = float(evaluation.get("min_score", 0.0) or 0.0)
        rounds = int(state.get("revision_rounds") or evaluation.get("revision_rounds") or 0)
        rubric = evaluation.get("rubric") or {}
        rubric_score = float(rubric.get("score", score) or score)
        grade = str(rubric.get("grade") or "")
        lines.append(
            f"*Quality evaluation: {score:.2f}/10 (target >= {min_score:.2f}; "
            f"revision rounds: {rounds}; unified rubric {rubric_score:.2f}/10"
            + (f" {grade}" if grade else "")
            + ")*"
        )
        breakdown = rubric.get("breakdown") or {}
        if breakdown:
            llm_score = evaluation.get("llm_score")
            advisory = (
                f"; LLM advisory {float(llm_score):.2f}/10"
                if llm_score is not None
                else ""
            )
            lines.append(
                f"*Rubric breakdown: grounding {float(breakdown.get('grounding', 0.0)):.2f}/7, "
                f"structure {float(breakdown.get('section_structure', 0.0)):.2f}, "
                f"word budget {float(breakdown.get('word_budget', 0.0)):.2f}, "
                f"source diversity {float(breakdown.get('source_diversity', 0.0)):.2f}"
                f"{advisory}*"
            )
    review = state.get("review_metadata") or {}
    if review:
        edited = review.get("edited_indices") or []
        feedback = str(review.get("feedback") or "").strip()
        stage = review.get("stage") or "final"
        review_line = (
            f"*Human review: {review.get('action', 'approve')}; "
            f"stage={stage}; approved={bool(review.get('approved', True))}; "
            f"edited sections={edited}"
        )
        score_at_review = review.get("evaluation_score_at_review")
        if score_at_review is not None:
            review_line += (
                f"; evaluation score at review={float(score_at_review):.2f}/10"
            )
        rounds_at_review = review.get("revision_rounds_at_review")
        if rounds_at_review is not None:
            review_line += f"; revision rounds at review={rounds_at_review}"
        if feedback:
            review_line += f"; feedback: {feedback[:160]}"
        lines.append(review_line + "*")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

_HTML_CSS = """\
:root { color-scheme: light; }
body { font-family: Georgia, 'Times New Roman', serif; max-width: 46rem;
       margin: 3rem auto; padding: 0 1.5rem; line-height: 1.65; color: #1a1a1a; }
h1 { font-size: 2rem; border-bottom: 3px solid #2c5f8a; padding-bottom: .4rem; }
h2 { font-size: 1.4rem; color: #2c5f8a; margin-top: 2rem;
     border-bottom: 1px solid #e0e0e0; padding-bottom: .25rem; }
h3 { font-size: 1.15rem; margin-top: 1.4rem; }
a { color: #2c5f8a; text-decoration: none; }
a:hover { text-decoration: underline; }
table { border-collapse: collapse; width: 100%; margin: 1rem 0; }
th, td { border: 1px solid #ccc; padding: .4rem .6rem; text-align: left; }
th { background: #f4f7fa; }
code { background: #f4f4f4; padding: .1rem .3rem; border-radius: 3px;
       font-size: .9em; }
pre { background: #f4f4f4; padding: .8rem; overflow-x: auto; border-radius: 4px; }
hr { border: none; border-top: 1px solid #ddd; margin: 2rem 0; }
"""


def _inject_heading_ids(html_body: str) -> str:
    """Add GitHub-style ids to h1-h3 so TOC anchors work.

    Duplicate heading text gets a ``-1`` / ``-2`` suffix (GitHub behaviour)
    so every anchor stays unique.
    """
    seen: dict[str, int] = {}

    def repl(match: re.Match) -> str:
        open_tag, inner, close_tag = match.groups()
        text = re.sub(r"<[^>]+>", "", inner).strip()
        base = heading_anchor(text)
        count = seen.get(base, 0)
        anchor = base if count == 0 else f"{base}-{count}"
        seen[base] = count + 1
        return f'{open_tag[:-1]} id="{anchor}">{inner}{close_tag}'

    return re.sub(r"^(<h[1-3]>)(.*?)(</h[1-3]>)", repl, html_body, flags=re.MULTILINE)


_ALLOWED_HTML_TAGS = {
    "h1", "h2", "h3", "h4", "h5", "h6", "p", "div", "span", "blockquote",
    "ul", "ol", "li", "strong", "em", "b", "i", "code", "pre", "hr", "br",
    "table", "thead", "tbody", "tr", "th", "td", "a",
}
_ALLOWED_HTML_ATTRS = {
    "h1": {"id"}, "h2": {"id"}, "h3": {"id"}, "h4": {"id"}, "h5": {"id"}, "h6": {"id"},
    "a": {"href", "title"},
    "code": {"class"},
    "th": {"colspan", "rowspan"}, "td": {"colspan", "rowspan"},
}
_DANGEROUS_HTML_TAGS = {
    "script", "style", "iframe", "frame", "frameset", "object", "embed",
    "form", "input", "button", "textarea", "select", "option", "meta", "link",
    "base", "svg", "math", "img", "video", "audio", "source", "canvas", "template",
    "noscript",
}
_SAFE_HREF_SCHEMES = {"http", "https", "mailto"}
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_SAFE_CODE_CLASS_RE = re.compile(r"^(language-)?[A-Za-z0-9_-]+$")


def _safe_href(href: str) -> bool:
    href = (href or "").strip()
    if href.startswith("#"):
        return True
    try:
        parsed = urlparse(href)
    except ValueError:
        return False
    return parsed.scheme.lower() in _SAFE_HREF_SCHEMES


def _sanitize_html_fragment(html_body: str) -> str:
    """Allowlist-sanitize rendered report HTML (defends against raw HTML/JS
    injected through untrusted LLM or web content).
    """
    from lxml import html as lxml_html

    try:
        root = lxml_html.fromstring(f"<div>{html_body}</div>")
    except Exception:  # noqa: BLE001 - malformed HTML: escape rather than trust
        return _escape_html(html_body)

    elements = list(root.iterdescendants())
    for el in elements:
        parent = el.getparent()
        if parent is None:
            continue
        tag = el.tag.lower() if isinstance(el.tag, str) else None
        if tag is None:
            # Comments / processing instructions: drop safely.
            tail = el.tail
            if tail:
                prev = el.getprevious()
                if prev is not None:
                    prev.tail = (prev.tail or "") + tail
                else:
                    parent.text = (parent.text or "") + tail
            parent.remove(el)
            continue
        if tag in _DANGEROUS_HTML_TAGS:
            tail = el.tail
            if tail:
                prev = el.getprevious()
                if prev is not None:
                    prev.tail = (prev.tail or "") + tail
                else:
                    parent.text = (parent.text or "") + tail
            parent.remove(el)
            continue
        if tag not in _ALLOWED_HTML_TAGS:
            el.drop_tag()
            continue
        allowed = _ALLOWED_HTML_ATTRS.get(tag, set())
        for key in list(el.attrib):
            lower = key.lower()
            value = el.attrib[key]
            if lower not in allowed:
                del el.attrib[key]
            elif lower == "href" and not _safe_href(value):
                del el.attrib[key]
            elif lower == "id" and not _SAFE_ID_RE.match(value):
                del el.attrib[key]
            elif lower == "class" and tag == "code" and not _SAFE_CODE_CLASS_RE.match(value):
                del el.attrib[key]
    serialized = lxml_html.tostring(root, encoding="unicode")
    wrapper_prefix = "<div>"
    wrapper_suffix = "</div>"
    if serialized.startswith(wrapper_prefix) and serialized.endswith(wrapper_suffix):
        return serialized[len(wrapper_prefix): -len(wrapper_suffix)]
    return serialized


def markdown_to_html(md: str, title: str = "Report") -> str:
    import markdown

    raw_body = markdown.markdown(md, extensions=["tables", "sane_lists", "fenced_code"])
    body = _sanitize_html_fragment(raw_body)
    body = _inject_heading_ids(body)
    html_title = _escape_html(title.strip() or "Report")
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html_title}</title>\n"
        f"<style>{_HTML_CSS}</style>\n</head>\n<body>\n{body}\n</body>\n</html>\n"
    )


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def report_title(state: ReportState, settings: Settings) -> str:
    """The report title used in the H1 and the HTML <title>."""
    topic = state.get("topic", "")
    outline = state.get("outline") or {}
    return (outline.get("report_title") or topic or "Untitled Report").strip()


def _escape_html(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write_report_files(md: str, state: ReportState, settings: Settings) -> list[str]:
    """Write the report to `<out_dir>/<timestamp>-<slug>.{md,html}`."""
    out_dir = Path(settings.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = slugify(state.get("topic", "report"))
    attempt = 0
    while attempt < 1000:
        suffix = f"-{attempt}" if attempt else ""
        base = out_dir / f"{stamp}-{slug}{suffix}"
        md_path = base.with_suffix(".md")
        html_path = base.with_suffix(".html")
        try:
            fd = os.open(md_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
            os.close(fd)
        except FileExistsError:
            attempt += 1
            continue
        if settings.also_html and html_path.exists():
            md_path.unlink(missing_ok=True)
            attempt += 1
            continue
        break
    else:
        raise RuntimeError("could not allocate a unique report filename")

    paths: list[str] = []
    md_path.write_text(md, encoding="utf-8")
    paths.append(str(md_path))

    if settings.also_html:
        try:
            html_path.write_text(
                markdown_to_html(md, title=report_title(state, settings)),
                encoding="utf-8",
            )
            paths.append(str(html_path))
        except Exception as exc:  # noqa: BLE001 - html is a bonus, not fatal
            state.setdefault("errors", []).append(f"html rendering skipped: {exc}")

    return paths
