"""Tests for multi-provider fallback in report_agent.llm."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from report_agent.config import Settings
from report_agent.llm import (
    _FallbackChatModel,
    _FallbackRunnable,
    _is_connection_error,
    get_llm_with_fallback,
)


class TestIsConnectionError:
    def test_connection_error(self):
        assert _is_connection_error(ConnectionError("refused")) is True

    def test_non_connection_error(self):
        assert _is_connection_error(ValueError("bad input")) is False
        assert _is_connection_error(RuntimeError("oops")) is False

    def test_connect_timeout_subclass(self):
        class ConnectTimeout(ConnectionError):
            pass
        assert _is_connection_error(ConnectTimeout("timed out")) is True

    def test_apiconnectionerror_by_name(self):
        """openai exceptions may not be importable, but name matching works."""
        class APITimeoutError(Exception):
            pass

        class APIConnectionError(Exception):
            pass

        assert _is_connection_error(APITimeoutError("timed out")) is True
        assert _is_connection_error(APIConnectionError("connection failed")) is True

    def test_wrapped_connection_error_cause(self):
        cause = ConnectionError("refused")
        wrapped = RuntimeError("wrapper failed")
        wrapped.__cause__ = cause
        assert _is_connection_error(wrapped) is True

    def test_real_httpx_transport_errors(self):
        import httpx

        for exc in (
            httpx.ConnectError("connect failed"),
            httpx.ReadError("read failed"),
            httpx.ProxyError("proxy failed"),
            httpx.WriteError("write failed"),
            httpx.RemoteProtocolError("remote protocol failed"),
            httpx.TimeoutException("timed out"),
        ):
            assert _is_connection_error(exc) is True

    def test_real_openai_transient_exceptions(self):
        import httpx
        import openai

        request = httpx.Request("GET", "http://example.test")
        assert _is_connection_error(
            openai.APIConnectionError(message="connection failed", request=request)
        ) is True
        assert _is_connection_error(openai.APITimeoutError(request=request)) is True
        assert _is_connection_error(
            openai.RateLimitError(
                message="rate limited",
                response=httpx.Response(429, request=request),
                body=None,
            )
        ) is True
        assert _is_connection_error(
            openai.InternalServerError(
                message="server error",
                response=httpx.Response(500, request=request),
                body=None,
            )
        ) is True
        assert _is_connection_error(
            openai.BadRequestError(
                message="bad request",
                response=httpx.Response(400, request=request),
                body=None,
            )
        ) is False

    def test_non_matching_name_and_status_code_policy(self):
        class NotConnectionError(Exception):
            pass

        class HttpStatusError(Exception):
            def __init__(self, status_code: int):
                self.status_code = status_code

        assert _is_connection_error(NotConnectionError("ordinary failure")) is False
        assert _is_connection_error(HttpStatusError(408)) is True
        assert _is_connection_error(HttpStatusError(429)) is True
        assert _is_connection_error(HttpStatusError(503)) is True
        assert _is_connection_error(HttpStatusError(400)) is False


class TestFallbackConfig:
    def test_no_fallback_returns_plain_client(self):
        s = Settings()
        s.fallback_base_url = ""
        s.fallback_model = ""
        s.fallback_api_key = ""
        client = get_llm_with_fallback(s)
        assert not isinstance(client, _FallbackChatModel)

    def test_fallback_configured_returns_wrapper(self):
        s = Settings()
        s.fallback_base_url = "http://fallback:3000/v1"
        s.fallback_model = "fallback-model"
        s.fallback_api_key = "fallback-key"
        client = get_llm_with_fallback(s)
        assert isinstance(client, _FallbackChatModel)


class TestFallbackChatModel:
    """Test _FallbackChatModel directly with mock primary/fallback."""

    @staticmethod
    def _make_client() -> _FallbackChatModel:
        primary = MagicMock()
        fallback = MagicMock()
        fallback.openai_api_base = "http://fallback/v1"
        return _FallbackChatModel(primary, fallback)

    def test_primary_success_no_fallback(self):
        client = self._make_client()
        client._primary.invoke.return_value = "primary-response"
        result = client.invoke([])
        assert result == "primary-response"
        client._fallback.invoke.assert_not_called()

    def test_primary_connection_error_falls_back(self):
        client = self._make_client()
        client._primary.invoke.side_effect = ConnectionError("connection refused")
        client._fallback.invoke.return_value = "fallback-response"
        result = client.invoke([])
        assert result == "fallback-response"

    def test_primary_non_connection_error_raises(self):
        client = self._make_client()
        client._primary.invoke.side_effect = ValueError("bad model")
        with pytest.raises(ValueError, match="bad model"):
            client.invoke([])

    def test_fallback_also_fails_raises(self):
        client = self._make_client()
        client._primary.invoke.side_effect = ConnectionError("primary down")
        client._fallback.invoke.side_effect = ConnectionError("fallback down")
        with pytest.raises(ConnectionError, match="fallback down"):
            client.invoke([])

    def test_bind_tools_wraps_both_clients(self):
        client = self._make_client()
        client._primary.bind_tools.return_value = MagicMock()
        client._fallback.bind_tools.return_value = MagicMock()
        bound = client.bind_tools(["tool"], tool_choice="auto")
        assert isinstance(bound, _FallbackRunnable)
        client._primary.bind_tools.assert_called_once_with(["tool"], tool_choice="auto")
        client._fallback.bind_tools.assert_called_once_with(["tool"], tool_choice="auto")

        bound._primary.invoke.side_effect = ConnectionError("primary down")
        bound._fallback.invoke.return_value = "fallback-bound-response"
        assert bound.invoke([]) == "fallback-bound-response"
        bound._fallback.invoke.assert_called_once_with([])

    def test_ainvoke_falls_back(self):
        import asyncio

        client = self._make_client()

        async def primary_ainvoke(*args, **kwargs):
            raise ConnectionError("down")

        async def fallback_ainvoke(*args, **kwargs):
            return "async-fallback"

        client._primary.ainvoke = primary_ainvoke
        client._fallback.ainvoke = fallback_ainvoke
        assert asyncio.run(client.ainvoke([])) == "async-fallback"

    def test_stream_falls_back_before_first_chunk(self):
        client = self._make_client()
        client._primary.stream.side_effect = ConnectionError("down")
        client._fallback.stream.return_value = iter(["chunk1", "chunk2"])
        assert list(client.stream([])) == ["chunk1", "chunk2"]

    def test_astream_falls_back(self):
        import asyncio

        client = self._make_client()

        async def primary_astream(*args, **kwargs):
            raise ConnectionError("down")
            yield  # pragma: no cover

        async def fallback_astream(*args, **kwargs):
            yield "async-chunk"

        client._primary.astream = primary_astream
        client._fallback.astream = fallback_astream

        async def collect():
            return [chunk async for chunk in client.astream([])]

        assert asyncio.run(collect()) == ["async-chunk"]


class TestConnectionErrorDetection:
    def test_wrapped_connection_cause(self):
        class ConnectError(Exception):
            pass

        try:
            try:
                raise ConnectError("refused")
            except ConnectError as inner:
                raise RuntimeError("wrapped") from inner
        except RuntimeError as outer:
            assert _is_connection_error(outer) is True
