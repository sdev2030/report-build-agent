"""Report rendering and persistence.

Deterministic (no LLM calls): assembles the final document from state,
writes Markdown, and optionally renders HTML.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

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
        lines += [
            f"- [{s.get('heading', '')}](#{heading_anchor(s.get('heading', ''))})"
            for s in sections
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


def markdown_to_html(md: str, title: str = "Report") -> str:
    import markdown

    body = markdown.markdown(md, extensions=["tables", "sane_lists"])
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
    base = out_dir / f"{stamp}-{slugify(state.get('topic', 'report'))}"

    paths: list[str] = []
    md_path = base.with_suffix(".md")
    md_path.write_text(md, encoding="utf-8")
    paths.append(str(md_path))

    if settings.also_html:
        try:
            html_path = base.with_suffix(".html")
            html_path.write_text(
                markdown_to_html(md, title=report_title(state, settings)),
                encoding="utf-8",
            )
            paths.append(str(html_path))
        except Exception as exc:  # noqa: BLE001 - html is a bonus, not fatal
            state.setdefault("errors", []).append(f"html rendering skipped: {exc}")

    return paths
