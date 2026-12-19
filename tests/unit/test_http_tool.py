"""Step 6 unit tests: the restricted HTTP tool (spec §6.10).

Fully offline: a mock transport stands in for the network, so the tests
exercise method allow-listing, header/body limits, SSRF blocking
(including redirect re-validation), bounded streaming reads, binary
handling, cancellation, and per-turn client reuse.
"""
from __future__ import annotations

import asyncio
import ipaddress
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import pytest

from tools import netpolicy
from tools.http import (
    MAX_RESPONSE_BYTES,
    HttpLimits,
    HttpRequestTool,
    default_http_tools,
)
from tools.protocol import ToolContext


@pytest.fixture(autouse=True)
def no_dns(monkeypatch):
    """Keep the suite offline: hostname checks validate structure and
    literal IPs only (no getaddrinfo).  Full resolution behaviour —
    including localhost and mixed-record blocking — is covered by
    tests/unit/test_netpolicy.py with a faked resolver."""

    async def fast_check(url: str) -> str:
        url = netpolicy.validate_url(url)
        host = urlsplit(url).hostname or ""
        try:
            ipaddress.ip_address(host)
        except ValueError:
            return url  # pretend hostnames resolve publicly
        netpolicy._check_ip(ipaddress.ip_address(host))
        return url

    monkeypatch.setattr("tools.http.check_destination", fast_check)


def _ctx(workspace=None, cancel_event=None, **extra) -> ToolContext:
    return ToolContext(
        session_id="s1",
        workspace=Path(workspace or "."),
        cancel_event=cancel_event,
        extra=dict(extra),
    )


def _mock_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _text_handler(body: str = "hello world", status: int = 200, content_type: str = "text/plain"):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text=body, headers={"content-type": content_type})

    return handler


async def _run(tool: HttpRequestTool, args: dict, context: ToolContext):
    return await tool.execute({**args, "_call_id": "c1"}, context)


class TestMethodAllowList:
    @pytest.mark.anyio
    async def test_get_allowed(self):
        tool = HttpRequestTool(client_factory=lambda: _mock_client(_text_handler()))
        result = await _run(tool, {"url": "https://example.com/"}, _ctx())
        assert result.ok and "hello world" in result.content

    @pytest.mark.anyio
    async def test_lowercase_method_normalized(self):
        tool = HttpRequestTool(client_factory=lambda: _mock_client(_text_handler()))
        result = await _run(tool, {"url": "https://example.com/", "method": "get"}, _ctx())
        assert result.ok

    @pytest.mark.parametrize("method", ["DELETE", "PUT", "PATCH", "OPTIONS", "TRACE", "CONNECT"])
    @pytest.mark.anyio
    async def test_other_methods_rejected(self, method):
        tool = HttpRequestTool(client_factory=lambda: _mock_client(_text_handler()))
        result = await _run(
            tool, {"url": "https://example.com/", "method": method}, _ctx()
        )
        assert not result.ok
        assert result.error_code == "invalid_arguments"

    @pytest.mark.anyio
    async def test_post_with_body(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["body"] = request.content.decode()
            return httpx.Response(200, text="ok")

        tool = HttpRequestTool(client_factory=lambda: _mock_client(handler))
        result = await _run(
            tool,
            {"url": "https://example.com/", "method": "POST", "body": "payload"},
            _ctx(),
        )
        assert result.ok
        assert seen["body"] == "payload"

    @pytest.mark.anyio
    async def test_body_only_for_post(self):
        tool = HttpRequestTool(client_factory=lambda: _mock_client(_text_handler()))
        result = await _run(
            tool, {"url": "https://example.com/", "body": "x"}, _ctx()
        )
        assert not result.ok
        assert result.error_code == "invalid_arguments"

    @pytest.mark.anyio
    async def test_oversized_body_rejected(self):
        tool = HttpRequestTool(
            limits=HttpLimits(max_request_body_bytes=10),
            client_factory=lambda: _mock_client(_text_handler()),
        )
        result = await _run(
            tool,
            {"url": "https://example.com/", "method": "POST", "body": "x" * 100},
            _ctx(),
        )
        assert not result.ok
        assert "exceeds" in result.content


class TestHeaders:
    @pytest.mark.anyio
    async def test_custom_header_sent(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["accept"] = request.headers.get("accept")
            return httpx.Response(200, text="ok")

        tool = HttpRequestTool(client_factory=lambda: _mock_client(handler))
        result = await _run(
            tool,
            {"url": "https://example.com/", "headers": {"Accept": "text/plain"}},
            _ctx(),
        )
        assert result.ok
        assert seen["accept"] == "text/plain"

    @pytest.mark.parametrize(
        "header", ["Authorization", "Cookie", "Proxy-Authorization", "X-API-Key"]
    )
    @pytest.mark.anyio
    async def test_sensitive_headers_rejected(self, header):
        tool = HttpRequestTool(client_factory=lambda: _mock_client(_text_handler()))
        result = await _run(
            tool, {"url": "https://example.com/", "headers": {header: "secret"}}, _ctx()
        )
        assert not result.ok
        assert "sensitive" in result.content

    @pytest.mark.anyio
    async def test_too_many_headers(self):
        tool = HttpRequestTool(client_factory=lambda: _mock_client(_text_handler()))
        headers = {f"X-H{i}": "v" for i in range(50)}
        result = await _run(tool, {"url": "https://example.com/", "headers": headers}, _ctx())
        assert not result.ok

    @pytest.mark.anyio
    async def test_non_string_header_value(self):
        tool = HttpRequestTool(client_factory=lambda: _mock_client(_text_handler()))
        result = await _run(
            tool, {"url": "https://example.com/", "headers": {"X-A": 1}}, _ctx()
        )
        assert not result.ok


class TestSSRFPolicy:
    @pytest.mark.parametrize(
        "url",
        [
            "http://127.0.0.1:8080/",
            "http://10.0.0.5/",
            "http://192.168.0.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]/",
            "file:///etc/passwd",
            "ftp://example.com/",
        ],
    )
    @pytest.mark.anyio
    async def test_blocked_destinations_never_connect(self, url):
        def exploding_factory():
            raise AssertionError("client must not be created for blocked destinations")

        tool = HttpRequestTool(client_factory=exploding_factory)
        result = await _run(tool, {"url": url}, _ctx())
        assert not result.ok
        assert result.error_code == "blocked_destination"


class TestRedirects:
    @pytest.mark.anyio
    async def test_redirect_followed_and_validated(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "example.com":
                return httpx.Response(
                    302, headers={"location": "https://final.example/target"}
                )
            return httpx.Response(200, text="arrived")

        tool = HttpRequestTool(client_factory=lambda: _mock_client(handler))
        result = await _run(tool, {"url": "https://example.com/"}, _ctx())
        assert result.ok
        assert result.metadata["redirects"] == 1
        assert result.metadata["url"] == "https://final.example/target"

    @pytest.mark.anyio
    async def test_redirect_to_blocked_target(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(302, headers={"location": "http://127.0.0.1/steal"})

        tool = HttpRequestTool(client_factory=lambda: _mock_client(handler))
        result = await _run(tool, {"url": "https://example.com/"}, _ctx())
        assert not result.ok
        assert result.error_code == "blocked_destination"

    @pytest.mark.anyio
    async def test_redirect_loop_limit(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(302, headers={"location": "https://example.com/loop"})

        tool = HttpRequestTool(
            limits=HttpLimits(max_redirects=2),
            client_factory=lambda: _mock_client(handler),
        )
        result = await _run(tool, {"url": "https://example.com/"}, _ctx())
        assert not result.ok
        assert "redirect limit" in result.content

    @pytest.mark.anyio
    async def test_3xx_without_location_is_final(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(304)

        tool = HttpRequestTool(client_factory=lambda: _mock_client(handler))
        result = await _run(tool, {"url": "https://example.com/"}, _ctx())
        # 3xx without Location cannot be followed; treated as final.
        assert result.ok
        assert result.metadata["status"] == 304

    @pytest.mark.anyio
    @pytest.mark.parametrize("status", [301, 302, 303])
    async def test_redirect_after_post_becomes_get_without_body(self, status):
        # M-08: 301/302/303 rewrite the request to GET and drop the body.
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            if request.url.path == "/start":
                return httpx.Response(
                    status, headers={"location": "https://example.com/next"}
                )
            return httpx.Response(200, text="done")

        tool = HttpRequestTool(client_factory=lambda: _mock_client(handler))
        result = await _run(
            tool,
            {
                "url": "https://example.com/start",
                "method": "POST",
                "body": "payload",
            },
            _ctx(),
        )
        assert result.ok
        assert len(seen) == 2
        assert seen[1].method == "GET"
        assert seen[1].content == b""

    @pytest.mark.anyio
    @pytest.mark.parametrize("status", [307, 308])
    async def test_redirect_preserves_method_and_body(self, status):
        # M-08: 307/308 keep the original method and body.
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            if request.url.path == "/start":
                return httpx.Response(
                    status, headers={"location": "https://example.com/next"}
                )
            return httpx.Response(200, text="done")

        tool = HttpRequestTool(client_factory=lambda: _mock_client(handler))
        result = await _run(
            tool,
            {
                "url": "https://example.com/start",
                "method": "POST",
                "body": "payload",
            },
            _ctx(),
        )
        assert result.ok
        assert len(seen) == 2
        assert seen[1].method == "POST"
        assert seen[1].content == b"payload"


class TestEnvTrust:
    @pytest.mark.anyio
    async def test_default_client_never_trusts_environment(self, monkeypatch):
        # H-05: HTTP_PROXY/ALL_PROXY/netrc must never be honored, even
        # when the environment sets them — a proxy would bypass the SSRF
        # destination checks and inherit host proxy credentials.
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
        monkeypatch.setenv("HTTP_PROXY", "http://proxy.example:3128")
        monkeypatch.setenv("ALL_PROXY", "socks5://proxy.example:1080")
        from tools.http import _default_client

        client = _default_client()
        try:
            assert client.trust_env is False
        finally:
            await client.aclose()


class TestBoundedReads:
    @pytest.mark.anyio
    async def test_stream_truncated_at_cap(self):
        big = "x" * (500 * 1024)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=big, headers={"content-type": "text/plain"})

        tool = HttpRequestTool(
            limits=HttpLimits(max_response_bytes=1000),
            client_factory=lambda: _mock_client(handler),
        )
        result = await _run(tool, {"url": "https://example.com/"}, _ctx())
        assert result.ok
        assert result.truncated
        assert result.metadata["bytes_read"] <= 1000
        assert "truncated" in result.content

    @pytest.mark.anyio
    async def test_char_cap_via_context(self):
        tool = HttpRequestTool(client_factory=lambda: _mock_client(_text_handler("y" * 5000)))
        result = await _run(
            tool, {"url": "https://example.com/"}, _ctx(max_output_chars=100)
        )
        assert result.ok
        assert result.truncated
        assert result.metadata["bytes_read"] == 5000  # stream cap not hit

    @pytest.mark.anyio
    async def test_default_cap_constant(self):
        assert MAX_RESPONSE_BYTES == 256 * 1024

    @pytest.mark.anyio
    async def test_binary_not_decoded(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, content=b"\x00\x01\x02binary", headers={"content-type": "image/png"}
            )

        tool = HttpRequestTool(client_factory=lambda: _mock_client(handler))
        result = await _run(tool, {"url": "https://example.com/"}, _ctx())
        assert result.ok
        assert "binary response" in result.content
        assert result.metadata["bytes_read"] == 9


class TestMisc:
    @pytest.mark.anyio
    async def test_404_reports_http_error(self):
        tool = HttpRequestTool(client_factory=lambda: _mock_client(_text_handler("nope", 404)))
        result = await _run(tool, {"url": "https://example.com/"}, _ctx())
        assert not result.ok
        assert result.error_code == "http_error"
        assert "nope" in result.content

    @pytest.mark.anyio
    async def test_head_has_no_body(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="should-not-appear")

        tool = HttpRequestTool(client_factory=lambda: _mock_client(handler))
        result = await _run(tool, {"url": "https://example.com/", "method": "HEAD"}, _ctx())
        assert result.ok
        assert "(empty body)" in result.content

    @pytest.mark.anyio
    async def test_timeout_validation(self):
        tool = HttpRequestTool(client_factory=lambda: _mock_client(_text_handler()))
        result = await _run(tool, {"url": "https://example.com/", "timeout_seconds": 0}, _ctx())
        assert not result.ok
        assert result.error_code == "invalid_arguments"

    @pytest.mark.anyio
    async def test_timeout_surfaces_as_io_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("too slow")

        tool = HttpRequestTool(client_factory=lambda: _mock_client(handler))
        result = await _run(tool, {"url": "https://example.com/"}, _ctx())
        assert not result.ok
        assert result.error_code == "io_error"

    @pytest.mark.anyio
    async def test_client_reused_within_turn(self):
        created = []

        def factory():
            client = _mock_client(_text_handler())
            created.append(client)
            return client

        tool = HttpRequestTool(client_factory=factory)
        context = _ctx()
        await _run(tool, {"url": "https://example.com/"}, context)
        await _run(tool, {"url": "https://example.com/other"}, context)
        assert len(created) == 1
        assert context.extra["http_client"] is created[0]

    @pytest.mark.anyio
    async def test_cancellation_propagates(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="x" * 100_000)

        tool = HttpRequestTool(client_factory=lambda: _mock_client(handler))
        cancel = asyncio.Event()
        cancel.set()
        context = _ctx(cancel_event=cancel)
        with pytest.raises(asyncio.CancelledError):
            await _run(tool, {"url": "https://example.com/"}, context)

    def test_default_tools(self):
        tools = default_http_tools()
        assert [t.spec().name for t in tools] == ["http_request"]
        assert tools[0].spec().risk == "medium"