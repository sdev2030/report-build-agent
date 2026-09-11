"""ReAct tools for the research stage: web search + page reading.

Design goals:
- Never raise into the agent loop: on any failure (network, timeout, bad
  response) the tool returns a *structured failure message* so the ReAct agent
  can adapt (rephrase, try another source, or fall back to internal knowledge).
- Every surfaced result is registered in a `SourceRegistry` and gets a stable
  `[S#]` id the model can cite in its brief.
- Concurrency-safe: prefer `make_research_tools(registry, settings)` to build
  a tool pair bound to a *per-run* registry (used by `nodes.research_node`).
  The module-level `web_search` / `web_fetch` (backed by the process-wide
  `SOURCE_REGISTRY`) remain for backward compatibility.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

import requests
from langchain.tools import tool

from ..citations import SOURCE_REGISTRY
from ..config import Settings

_UA = "Mozilla/5.0 (compatible; ReportAgent/1.0; local research agent)"
_URL_RE = re.compile(r"^https?://", re.IGNORECASE)

# Module-level settings handle, bound at graph build time (see nodes.py).
_settings: Settings | None = None


def configure(settings: Settings) -> None:
    """Bind the run's Settings to the tool layer."""
    global _settings
    _settings = settings


def _cfg() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def _run_with_timeout(fn, timeout_s: int):
    """Run `fn` on a worker thread; return (result, error_message_or_None)."""
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        future = executor.submit(fn)
        try:
            return future.result(timeout=timeout_s), None
        except FutureTimeoutError:
            return None, f"timed out after {timeout_s}s"
        except Exception as exc:  # noqa: BLE001 - tools must not raise
            return None, f"{type(exc).__name__}: {str(exc)[:200]}"
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


# ---------------------------------------------------------------------------
# html -> text
# ---------------------------------------------------------------------------

_DROP_XPATH = "//script | //style | //noscript | //template | //form | //iframe | //nav | //aside | //footer"


def html_to_text(html_text: str) -> str:
    """Extract readable text from an HTML document (lxml + regex fallback)."""
    text: str | None = None
    try:
        from lxml import html as lxml_html

        doc = lxml_html.fromstring(html_text)
        for el in doc.xpath(_DROP_XPATH):
            if el.getparent() is not None:
                el.getparent().remove(el)
        text = doc.text_content()
    except Exception:  # noqa: BLE001 - malformed HTML falls back to regex
        text = None
    if text is None:
        text = re.sub(
            r"<(script|style|noscript)[^>]*>.*?</\1>",
            " ",
            html_text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[ \t\r]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def _fetch_url(url: str, timeout_s: int):
    resp = requests.get(
        url,
        headers={"User-Agent": _UA, "Accept": "text/html,application/xhtml+xml"},
        timeout=timeout_s,
        allow_redirects=True,
    )
    resp.raise_for_status()
    return resp.text


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool
def web_search(query: str) -> str:
    """Search the web for current information on a topic.

    Use focused, keyword-style queries. Run several searches from different
    angles (definition, latest developments, data, criticism) to build
    coverage.

    Args:
        query: The search query.

    Returns:
        A numbered list of results, each with a stable source id [S#],
        title, URL, and snippet. Register [S#] ids in your brief when you
        cite them later.
    """
    return _web_search(query, _cfg(), SOURCE_REGISTRY)


@tool
def web_fetch(url: str) -> str:
    """Fetch a web page and return its readable text content.

    Use this to read the most promising results from web_search in full.

    Args:
        url: Full http(s) URL of the page to read.

    Returns:
        The page's main readable text, truncated. On failure, a short
        diagnostic message instead.
    """
    return _web_fetch(url, _cfg(), SOURCE_REGISTRY)


# ---------------------------------------------------------------------------
# Per-run tool factories (concurrency-safe: bound to their own registry)
# ---------------------------------------------------------------------------

SEARCH_DOC = """Search the web for current information on a topic.

Use focused, keyword-style queries. Run several searches from different
angles (definition, latest developments, data, criticism) to build
coverage.

Args:
    query: The search query.

Returns:
    A numbered list of results, each with a stable source id [S#],
    title, URL, and snippet. Register [S#] ids in your brief when you
    cite them later.
"""

FETCH_DOC = """Fetch a web page and return its readable text content.

Use this to read the most promising results from web_search in full.

Args:
    url: Full http(s) URL of the page to read.

Returns:
    The page's main readable text, truncated. On failure, a short
    diagnostic message instead.
"""


def make_research_tools(registry: SourceRegistry, settings: Settings) -> list:
    """Build `web_search` + `web_fetch` tools bound to a per-run registry.

    Each report run gets its own registry so concurrent runs (e.g. via the
    API server) never clobber each other's `[S#]` ids.
    """

    @tool("web_search", description=SEARCH_DOC)
    def _search(query: str) -> str:
        return _web_search(query, settings, registry)

    @tool("web_fetch", description=FETCH_DOC)
    def _fetch(url: str) -> str:
        return _web_fetch(url, settings, registry)

    return [_search, _fetch]


def _web_search(query: str, settings: Settings, registry: SourceRegistry) -> str:
    q = (query or "").strip()
    if not q:
        return "Empty query. Provide a concrete search query."

    def _do_search():
        from ddgs import DDGS

        with DDGS() as ddgs:
            return list(ddgs.text(q, max_results=settings.web_search_results))

    results, err = _run_with_timeout(_do_search, settings.web_search_timeout_s)
    if err is not None:
        return (
            f"web_search unavailable ({err}). Rely on your own knowledge and "
            "note this limitation explicitly in the brief's source quality notes."
        )
    if not results:
        return "No results found. Try rephrasing the query with different keywords."

    lines = []
    for r in results or []:
        if not isinstance(r, dict):
            continue
        title = str(r.get("title") or "").strip()
        url = str(r.get("href") or r.get("url") or "").strip()
        body = str(r.get("body") or r.get("snippet") or "").strip()
        if not url:
            continue
        source_id = registry.register(title, url, body)
        lines.append(f"[S{source_id}] {title or url}\nURL: {url}\n{body[:240]}")

    if not lines:
        return "Search returned no usable results. Try a different query."
    return "Web search results:\n\n" + "\n\n".join(lines)


def _web_fetch(url: str, settings: Settings, registry: SourceRegistry) -> str:
    url = (url or "").strip()
    if not _URL_RE.match(url):
        return "Invalid URL. Provide a full http:// or https:// link."

    page, err = _run_with_timeout(
        lambda: _fetch_url(url, settings.web_fetch_timeout_s),
        settings.web_fetch_timeout_s + 5,
    )
    if err is not None:
        return (
            f"web_fetch failed for {url} ({err}). Use other sources or your "
            "own knowledge, and note the gap."
        )

    text = html_to_text(page or "")
    if len(text) < 150:
        return (
            f"Page at {url} returned little readable text "
            f"({len(text)} chars). Try another source."
        )
    limit = settings.web_fetch_max_chars
    if len(text) > limit:
        text = text[:limit] + "\n[... truncated ...]"
    return text
