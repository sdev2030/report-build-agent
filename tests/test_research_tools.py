"""Hermetic tests for research web tools: SSRF protection and fetch limits."""

from __future__ import annotations

from report_agent.citations import SourceRegistry
from report_agent.config import Settings
from report_agent.tools import research as tools


class FakeResponse:
    def __init__(self, status_code=200, headers=None, chunks=None, encoding="utf-8"):
        self.status_code = status_code
        self.headers = headers or {}
        self._chunks = chunks or []
        self.encoding = encoding
        self.closed = False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=8192):
        for chunk in self._chunks:
            yield chunk

    def close(self):
        self.closed = True


def _settings(**overrides) -> Settings:
    s = Settings()
    s.db_path = ""
    for key, value in overrides.items():
        setattr(s, key, value)
    return s


class TestUrlValidation:
    def test_blocks_loopback_and_metadata_literals(self):
        for url in (
            "http://127.0.0.1:8888/v1",
            "http://169.254.169.254/latest/meta-data",
            "http://[::1]/",
            "http://10.0.0.1/internal",
        ):
            err = tools._validate_url(url)
            assert err is not None
            assert "non-public address" in err

    def test_rejects_bad_schemes_and_credentials(self):
        assert tools._validate_url("ftp://example.com/file") is not None
        assert tools._validate_url("http://user:pass@example.com/") is not None
        assert tools._validate_url("http:///no-host") is not None

    def test_blocks_hostname_resolving_to_private_ip(self, monkeypatch):
        def fake_getaddrinfo(host, port, **kwargs):
            return [(2, 1, 0, "", ("192.168.1.10", port))]

        monkeypatch.setattr(tools.socket, "getaddrinfo", fake_getaddrinfo)
        err = tools._validate_url("https://internal.example.test/secret")
        assert err is not None
        assert "non-public address" in err


def _install_public_dns(monkeypatch, ip="93.184.216.34"):
    def fake_getaddrinfo(host, port, **kwargs):
        return [(2, 1, 0, "", (ip, port))]

    monkeypatch.setattr(tools.socket, "getaddrinfo", fake_getaddrinfo)


def test_public_fetch_is_capped_and_validated(monkeypatch):
    _install_public_dns(monkeypatch)
    body = b"<html><body><p>" + b"readable content. " * 30 + b"</p></body></html>"
    fake_resp = FakeResponse(200, {"content-type": "text/html; charset=utf-8"}, chunks=[body])
    captured = []

    def fake_get(url, **kwargs):
        captured.append((url, kwargs))
        return fake_resp

    monkeypatch.setattr(tools, "_request_get", fake_get)
    s = _settings(web_fetch_max_chars=1000, web_fetch_max_bytes=500000)
    out = tools._web_fetch("https://example.com/page", s, SourceRegistry())
    assert "readable content" in out
    assert captured[0][1]["pinned_ip"] == "93.184.216.34"
    assert captured[0][1]["server_hostname"] == "example.com"
    assert captured[0][1]["timeout_s"] == s.web_fetch_timeout_s
    assert fake_resp.closed


def test_private_host_blocked_before_any_request(monkeypatch):
    def fake_getaddrinfo(host, port, **kwargs):
        return [(2, 1, 0, "", ("127.0.0.1", port))]

    monkeypatch.setattr(tools.socket, "getaddrinfo", fake_getaddrinfo)
    called = []

    def fake_get(url, **kwargs):
        called.append(url)
        return FakeResponse()

    monkeypatch.setattr(tools, "_request_get", fake_get)
    out = tools._web_fetch("http://localhost:8888/v1/models", _settings(), SourceRegistry())
    assert "web_fetch failed" in out
    assert "non-public" in out
    assert not called


def test_redirect_to_private_target_is_blocked(monkeypatch):
    _install_public_dns(monkeypatch)
    fake_resp = FakeResponse(302, {"location": "http://127.0.0.1/secret"}, chunks=[])
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return fake_resp

    monkeypatch.setattr(tools, "_request_get", fake_get)
    out = tools._web_fetch("https://example.com/redirect", _settings(), SourceRegistry())
    assert "web_fetch failed" in out
    assert "non-public" in out
    assert calls == ["https://example.com/redirect"]
    assert fake_resp.closed


def test_unsupported_content_type_rejected(monkeypatch):
    _install_public_dns(monkeypatch)
    fake_resp = FakeResponse(200, {"content-type": "application/pdf"}, chunks=[b"%PDF-1.4"])
    monkeypatch.setattr(tools, "_request_get", lambda url, **kwargs: fake_resp)
    out = tools._web_fetch("https://example.com/file.pdf", _settings(), SourceRegistry())
    assert "web_fetch failed" in out
    assert "unsupported content type" in out
    assert fake_resp.closed


def test_fetch_url_byte_cap(monkeypatch):
    _install_public_dns(monkeypatch)
    fake_resp = FakeResponse(200, {"content-type": "text/html"}, chunks=[b"A" * 1000])
    monkeypatch.setattr(tools, "_request_get", lambda url, **kwargs: fake_resp)
    text, err = tools._fetch_url("https://example.com/big", 30, max_bytes=100)
    assert err is None
    assert len(text) == 100
    assert fake_resp.closed


def test_dns_rebinding_uses_validated_ip_only_once(monkeypatch):
    answers = ["93.184.216.34", "127.0.0.1"]
    calls = []

    def fake_getaddrinfo(host, port, **kwargs):
        calls.append(host)
        ip = answers[min(len(calls) - 1, len(answers) - 1)]
        return [(2, 1, 0, "", (ip, port))]

    monkeypatch.setattr(tools.socket, "getaddrinfo", fake_getaddrinfo)
    fake_resp = FakeResponse(
        200, {"content-type": "text/html"}, chunks=[b"<html><body>rebind test</body></html>"]
    )
    captured = []

    def fake_get(url, **kwargs):
        captured.append((url, kwargs))
        return fake_resp

    monkeypatch.setattr(tools, "_request_get", fake_get)
    text, err = tools._fetch_url("https://rebind.example.test/page", 30)
    assert err is None
    assert "rebind test" in text
    assert calls == ["rebind.example.test"]
    assert captured[0][1]["pinned_ip"] == "93.184.216.34"
    assert captured[0][1]["server_hostname"] == "rebind.example.test"


def test_pinned_adapter_connects_ip_with_sni_hostname():
    class FakePoolManager:
        def __init__(self):
            self.calls = []

        def connection_from_host(self, **kwargs):
            self.calls.append(kwargs)
            return object()

    adapter = tools._PinnedHTTPAdapter("93.184.216.34", "example.com")
    pool = FakePoolManager()
    adapter.poolmanager = pool  # type: ignore[assignment]
    prepared = tools.requests.Request("GET", "https://example.com/page").prepare()
    adapter.get_connection_with_tls_context(prepared, verify=True)
    assert pool.calls[0]["host"] == "93.184.216.34"
    assert pool.calls[0]["pool_kwargs"]["server_hostname"] == "example.com"
