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

import ipaddress
import re
import socket
from urllib.parse import urljoin, urlparse

import requests
from langchain.tools import tool
from requests.adapters import HTTPAdapter

from ..cache import TTLResponseCache
from ..citations import SOURCE_REGISTRY
from ..config import Settings

_UA = "Mozilla/5.0 (compatible; ReportAgent/1.0; local research agent)"
_URL_RE = re.compile(r"^https?://", re.IGNORECASE)
_MAX_REDIRECTS = 5

# Process-wide web retrieval cache (raw search results + fetched page text).
_WEB_CACHE = TTLResponseCache(max_entries=256, ttl_s=1800)


def clear_web_caches() -> None:
    _WEB_CACHE.clear()


def _configure_web_cache(settings: Settings) -> None:
    _WEB_CACHE.configure(
        max_entries=settings.web_cache_max_entries,
        ttl_s=settings.web_cache_ttl_s,
    )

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


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True only for globally routable unicast addresses."""
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    if ip.version == 4 and ip in ipaddress.ip_network("100.64.0.0/10"):
        return False
    return bool(
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


class _PinnedHTTPAdapter(HTTPAdapter):
    """Connect to one validated IP while preserving Host and TLS SNI identity.

    DNS is resolved only once during validation; the adapter prevents urllib3
    from resolving the hostname again for the actual connection, which closes
    the DNS-rebinding TOCTOU window.
    """

    def __init__(self, pinned_ip: str, server_hostname: str) -> None:
        self._pinned_ip = pinned_ip
        self._server_hostname = server_hostname
        super().__init__()

    def get_connection_with_tls_context(
        self, request, verify, proxies=None, cert=None
    ):
        if proxies:
            raise RuntimeError("proxies are disabled for pinned web_fetch requests")
        host_params, pool_kwargs = self.build_connection_pool_key_attributes(
            request, verify, cert
        )
        scheme = str(host_params.get("scheme") or "http").lower()
        port = host_params.get("port") or (443 if scheme == "https" else 80)
        pool_kwargs = dict(pool_kwargs)
        if scheme == "https":
            pool_kwargs["server_hostname"] = self._server_hostname
        return self.poolmanager.connection_from_host(
            host=self._pinned_ip,
            port=port,
            scheme=scheme,
            pool_kwargs=pool_kwargs,
        )


def _validate_url_target(url: str) -> tuple[str | None, tuple[str, str] | None]:
    """Validate URL and return (error, (hostname, validated_ip))."""
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        return "unsupported URL scheme (only http/https allowed)", None
    if parsed.username or parsed.password:
        return "credentials in URL are not allowed", None
    host = parsed.hostname
    if not host:
        return "URL has no host", None
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError:
        return "URL has an invalid port", None
    # IP literals need no DNS lookup; validate directly (and never trust a
    # resolver to report a loopback literal as public).
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None
    if literal_ip is not None:
        if not _is_public_ip(literal_ip):
            return f"non-public address {literal_ip} blocked (SSRF protection)", None
        return None, (host, str(literal_ip))
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, OSError) as exc:  # noqa: BLE001
        return f"host resolution failed: {exc}", None
    if not infos:
        return f"host {host!r} did not resolve", None
    validated_ip: str | None = None
    for info in infos:
        ip_str = str(info[4][0]).split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            return f"resolved invalid IP address {ip_str!r}", None
        if not _is_public_ip(ip):
            return f"non-public address {ip} blocked (SSRF protection)", None
        if validated_ip is None:
            validated_ip = str(ip)
    if validated_ip is None:
        return f"host {host!r} did not resolve to a public address", None
    return None, (host, validated_ip)


def _validate_url(url: str) -> str | None:
    """Validate URL scheme/host and block SSRF targets; return error or None."""
    error, _ = _validate_url_target(url)
    return error


def _request_get(
    url: str,
    *,
    pinned_ip: str,
    server_hostname: str,
    timeout_s: int,
    headers: dict[str, str],
):
    """Issue one pinned GET request without proxy or DNS re-resolution."""
    session = requests.Session()
    session.trust_env = False
    adapter = _PinnedHTTPAdapter(pinned_ip, server_hostname)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    resp = session.get(
        url,
        headers=headers,
        timeout=(timeout_s, timeout_s),
        allow_redirects=False,
        stream=True,
        proxies={},
    )
    # Keep the session alive until the streaming response is closed.
    setattr(resp, "_reportagent_session", session)  # type: ignore[attr-defined]
    return resp


# ---------------------------------------------------------------------------
# html -> text
# ---------------------------------------------------------------------------

_DROP_XPATH = "//script | //style | //noscript | //template | //form | //iframe | //nav | //aside | //footer"
_HTML_BOILERPLATE_LINE_RE = re.compile(
    r"^(skip to|sign in|log in|subscribe|advertisement|accept (all )?cookies|"
    r"cookie (policy|notice)|privacy policy|terms of (use|service)|follow us|"
    r"share this|menu|home|search|newsletter)$",
    re.IGNORECASE,
)


def html_to_text(html_text: str) -> str:
    """Extract readable main text from an HTML document (lxml + regex fallback).

    Prefers ``<article>``/``<main>`` content when present to avoid headers,
    navigation menus, sidebars, and footers contaminating evidence passages.
    """
    text: str | None = None
    try:
        from lxml import html as lxml_html

        doc = lxml_html.fromstring(html_text)
        for el in doc.xpath(_DROP_XPATH):
            if el.getparent() is not None:
                el.getparent().remove(el)
        main_nodes = doc.xpath("//article | //main")
        if main_nodes:
            parts = [el.text_content().strip() for el in main_nodes]
            text = "\n\n".join(part for part in parts if part)
        else:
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
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not _HTML_BOILERPLATE_LINE_RE.match(line.strip())
    ]
    return "\n".join(lines).strip()


def _fetch_url(
    url: str,
    timeout_s: int,
    max_bytes: int = 500_000,
    settings: Settings | None = None,
):
    """Fetch a URL with SSRF validation, bounded redirects, byte cap, and cache.

    Returns (text, error_message) where exactly one is None.
    """
    headers = {"User-Agent": _UA, "Accept": "text/html,application/xhtml+xml,text/plain"}
    current = url
    max_bytes = max(1, int(max_bytes or 500_000))
    cache_enabled = bool(settings.web_cache_enabled) if settings is not None else False
    cache_key = None
    if cache_enabled and settings is not None:
        _configure_web_cache(settings)
        cache_key = (
            "fetch",
            url.strip(),
            int(timeout_s),
            max_bytes,
        )
        hit = _WEB_CACHE.get(cache_key)
        if hit is not None:
            return hit
    try:
        for redirect_count in range(_MAX_REDIRECTS + 1):
            validation_error, target = _validate_url_target(current)
            if validation_error is not None:
                return None, f"blocked URL {current}: {validation_error}"
            assert target is not None
            hostname, pinned_ip = target
            resp = _request_get(
                current,
                pinned_ip=pinned_ip,
                server_hostname=hostname,
                timeout_s=timeout_s,
                headers=headers,
            )
            try:
                if resp.status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("location")
                    if not location:
                        return None, "redirect without Location header"
                    if redirect_count >= _MAX_REDIRECTS:
                        return None, f"too many redirects (limit {_MAX_REDIRECTS})"
                    current = urljoin(current, location)
                    continue
                resp.raise_for_status()
                ctype = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
                if ctype and not (
                    ctype.startswith("text/")
                    or ctype in ("application/xhtml+xml", "application/xml")
                ):
                    return None, f"unsupported content type {ctype!r}"
                data = bytearray()
                for chunk in resp.iter_content(chunk_size=8192):
                    if chunk:
                        data.extend(chunk)
                        if len(data) >= max_bytes:
                            data = data[:max_bytes]
                            break
                encoding = resp.encoding or "utf-8"
                try:
                    text = bytes(data).decode(encoding, errors="replace")
                except LookupError:
                    text = bytes(data).decode("utf-8", errors="replace")
                if cache_key is not None:
                    _WEB_CACHE.set(cache_key, (text, None))
                return text, None
            finally:
                resp.close()
                session = getattr(resp, "_reportagent_session", None)
                if session is not None:
                    session.close()
    except Exception as exc:  # noqa: BLE001 - tools must not raise
        return None, f"{type(exc).__name__}: {str(exc)[:200]}"
    return None, "too many redirects"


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


def _ddgs_search(query: str, settings: Settings):
    """Run DDGS search with raw-result caching; returns (results, error)."""
    cache_enabled = bool(settings.web_cache_enabled)
    cache_key = (
        "search",
        query.strip().lower(),
        settings.web_search_results,
        settings.web_search_timeout_s,
    )
    if cache_enabled:
        _configure_web_cache(settings)
        hit = _WEB_CACHE.get(cache_key)
        if hit is not None:
            return hit, None
    try:
        from ddgs import DDGS

        with DDGS(timeout=settings.web_search_timeout_s) as ddgs:
            results = list(
                ddgs.text(query, max_results=settings.web_search_results)
            )
    except Exception as exc:  # noqa: BLE001 - tools must not raise
        return None, f"{type(exc).__name__}: {str(exc)[:200]}"
    if cache_enabled and results is not None:
        _WEB_CACHE.set(cache_key, results)
    return results, None


def _web_search(query: str, settings: Settings, registry: SourceRegistry) -> str:
    q = (query or "").strip()
    if not q:
        return "Empty query. Provide a concrete search query."

    results, err = _ddgs_search(q, settings)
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

    page, err = _fetch_url(
        url,
        settings.web_fetch_timeout_s,
        settings.web_fetch_max_bytes,
        settings,
    )
    if err is not None:
        registry.record_state(url, "unavailable")
        return (
            f"web_fetch failed for {url} ({err}). Use other sources or your "
            "own knowledge, and note the gap."
        )

    text = html_to_text(page or "")
    if len(text) < 150:
        registry.record_fetch(url, text, read_state="partial")
        return (
            f"Page at {url} returned little readable text "
            f"({len(text)} chars). Try another source."
        )
    limit = settings.web_fetch_max_chars
    truncated = len(text) > limit
    if truncated:
        text = text[:limit] + "\n[... truncated ...]"
    registry.record_fetch(
        url, text, read_state="partial" if truncated else "retrieved"
    )
    return text
