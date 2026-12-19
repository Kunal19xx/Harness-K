"""Restricted HTTP tool (spec §6.10, step 6).

RAM-first design:

- Responses are **streamed** in fixed-size chunks and reading stops as
  soon as the byte cap is reached — the full body is never buffered.
- One shared :class:`httpx.AsyncClient` per agent turn (bounded
  connection pool, keep-alive) lives on the per-run ``ToolContext`` and
  is closed by the loop at turn end; nothing persists between turns.
- Redirects are followed manually (bounded hop count) and **every hop
  re-validates the destination** through :mod:`tools.netpolicy`.
- No host proxy credentials or environment secrets are inherited: the
  client is constructed with explicit defaults only, and sensitive
  request headers are rejected.
"""
from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urljoin

import httpx

from tools.netpolicy import BlockedDestinationError, check_destination
from tools.protocol import Tool, ToolContext, ToolResult, ToolSpec

#: Streaming read cap — the tool never accumulates more than this plus
#: one chunk of slack (16 KiB).
MAX_RESPONSE_BYTES = 256 * 1024
_CHUNK_BYTES = 16 * 1024
MAX_REQUEST_BODY_BYTES = 64 * 1024
MAX_HEADER_VALUE_CHARS = 2048
MAX_HEADERS = 16
DEFAULT_TIMEOUT_SECONDS = 20.0
MAX_TIMEOUT_SECONDS = 60.0
MAX_REDIRECTS = 5
MAX_RESULT_CHARS = 12_000

ALLOWED_METHODS = frozenset({"GET", "HEAD", "POST"})
#: Headers the model must not set (credential exfiltration / confusion).
SENSITIVE_HEADERS = frozenset(
    {
        "authorization",
        "cookie",
        "proxy-authorization",
        "proxy-authenticate",
        "x-api-key",
        "set-cookie",
    }
)
_TEXT_MARKERS = ("text/", "json", "xml", "javascript", "csv", "html", "yaml")


@dataclass(frozen=True, slots=True)
class HttpLimits:
    """Conservative defaults; every cap bounds RAM, not just politeness."""

    max_response_bytes: int = MAX_RESPONSE_BYTES
    max_request_body_bytes: int = MAX_REQUEST_BODY_BYTES
    max_redirects: int = MAX_REDIRECTS
    default_timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_timeout_seconds: float = MAX_TIMEOUT_SECONDS


def _default_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        follow_redirects=False,
        # H-05: never trust the environment.  ``trust_env=True`` (the
        # httpx default) would honor HTTP_PROXY/ALL_PROXY/NO_PROXY and netrc
        # credentials, contradicting the no-inherited-secrets guarantee and
        # letting a proxy bypass the SSRF destination checks (the proxy
        # resolves the hostname, not us).
        trust_env=False,
        limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
        timeout=httpx.Timeout(DEFAULT_TIMEOUT_SECONDS, connect=10.0),
        headers={"User-Agent": "local-agent-http/1.0"},
    )


def _fail(call_id: str, message: str, code: str) -> ToolResult:
    return ToolResult(
        tool_call_id=call_id, name="http_request", content=message, ok=False, error_code=code
    )


class HttpRequestTool(Tool):
    """``http_request`` — explicitly requested HTTP through a restricted
    client (spec §6.10).  Idempotent reads (GET/HEAD) and bounded POSTs;
    every other method is rejected."""

    def __init__(
        self,
        limits: HttpLimits | None = None,
        client_factory: Callable[[], httpx.AsyncClient] | None = None,
    ) -> None:
        self._limits = limits or HttpLimits()
        self._client_factory = client_factory or _default_client

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="http_request",
            description=(
                "Make an explicitly requested HTTP/HTTPS request through a "
                "restricted client. Public destinations only (loopback, "
                "private, and link-local ranges are blocked); responses are "
                "streamed and truncated at a fixed cap. GET/HEAD/POST only."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "method": {"type": "string", "enum": sorted(ALLOWED_METHODS)},
                    "url": {"type": "string"},
                    "headers": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                        "description": "Optional request headers; sensitive "
                        "headers (Authorization, Cookie, ...) are rejected.",
                    },
                    "body": {"type": "string", "description": "POST body (bounded)."},
                    "timeout_seconds": {"type": "number"},
                },
                "required": ["url"],
            },
            risk="medium",
            group="http",
            parallel_safe=False,
        )

    # -- helpers ---------------------------------------------------------

    def _get_client(self, context: ToolContext) -> httpx.AsyncClient:
        client = context.extra.get("http_client")
        if not isinstance(client, httpx.AsyncClient):
            client = self._client_factory()
            context.extra["http_client"] = client
        return client

    def _validate_headers(self, raw: object) -> tuple[dict[str, str] | None, str]:
        if raw is None:
            return {}, ""
        if not isinstance(raw, dict):
            return None, "headers must be an object of string values"
        if len(raw) > MAX_HEADERS:
            return None, f"too many headers (max {MAX_HEADERS})"
        cleaned: dict[str, str] = {}
        for key, value in raw.items():
            if not isinstance(key, str) or not isinstance(value, str):
                return None, "headers must map strings to strings"
            lowered = key.strip().lower()
            if not lowered or any(not ch.isascii() for ch in key):
                return None, f"invalid header name: {key!r}"
            if lowered in SENSITIVE_HEADERS:
                return None, f"header {key!r} is sensitive and cannot be set by the model"
            if len(value) > MAX_HEADER_VALUE_CHARS:
                return None, f"header {key!r} value exceeds {MAX_HEADER_VALUE_CHARS} chars"
            cleaned[lowered] = value
        return cleaned, ""

    async def _read_bounded(
        self, response: httpx.Response, cap: int, context: ToolContext
    ) -> tuple[bytes, bool]:
        """Stream the body, stopping at ``cap`` bytes. Never buffers more
        than ``cap + _CHUNK_BYTES``; honours cancellation between chunks."""
        buffer = bytearray()
        truncated = False
        async for chunk in response.aiter_bytes(_CHUNK_BYTES):
            cancel = context.cancel_event
            if cancel is not None and cancel.is_set():
                raise asyncio.CancelledError
            if len(buffer) >= cap:
                # One extra chunk proves there is more data.
                truncated = bool(chunk)
                break
            room = cap - len(buffer)
            buffer.extend(chunk[:room])
        return bytes(buffer), truncated

    # -- execution ---------------------------------------------------------

    async def execute(self, arguments: Mapping[str, object], context: ToolContext) -> ToolResult:
        call_id = str(arguments.get("_call_id", ""))
        method = arguments.get("method", "GET")
        if not isinstance(method, str) or method.upper() not in ALLOWED_METHODS:
            return _fail(
                call_id,
                f"method not allowed: {method!r} (allowed: {', '.join(sorted(ALLOWED_METHODS))})",
                "invalid_arguments",
            )
        method = method.upper()
        limits = self._limits
        body = arguments.get("body")
        if body is not None:
            if not isinstance(body, str):
                return _fail(call_id, "body must be a string", "invalid_arguments")
            if method != "POST":
                return _fail(call_id, "body is only allowed with POST", "invalid_arguments")
            encoded = body.encode("utf-8")
            if len(encoded) > limits.max_request_body_bytes:
                return _fail(
                    call_id,
                    f"body exceeds {limits.max_request_body_bytes} bytes",
                    "invalid_arguments",
                )
        headers, header_error = self._validate_headers(arguments.get("headers"))
        if header_error:
            return _fail(call_id, header_error, "invalid_arguments")
        timeout = arguments.get("timeout_seconds", limits.default_timeout_seconds)
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool):
            return _fail(call_id, "timeout_seconds must be a number", "invalid_arguments")
        timeout = float(timeout)
        if not 0.1 <= timeout <= limits.max_timeout_seconds:
            return _fail(
                call_id,
                f"timeout_seconds must be between 0.1 and {limits.max_timeout_seconds}",
                "invalid_arguments",
            )

        url = arguments.get("url")
        try:
            current_url = await check_destination(url if isinstance(url, str) else "")
        except BlockedDestinationError as exc:
            return _fail(call_id, str(exc), "blocked_destination")

        client = self._get_client(context)
        redirects = 0
        response: httpx.Response | None = None
        try:
            while True:
                request = client.build_request(
                    method,
                    current_url,
                    headers=headers or None,
                    content=body,
                    timeout=httpx.Timeout(timeout, connect=10.0),
                )
                response = await client.send(request, stream=True)
                redirect_status = response.status_code if 300 <= response.status_code < 400 else None
                location = response.headers.get("location") if redirect_status else None
                if location:
                    await response.aclose()
                    response = None
                    redirects += 1
                    if redirects > limits.max_redirects:
                        return _fail(
                            call_id,
                            f"redirect limit exceeded ({limits.max_redirects})",
                            "io_error",
                        )
                    if redirect_status in (301, 302, 303):
                        # M-08: 301/302/303 historically rewrite the request
                        # to GET and drop the body; 307/308 must preserve
                        # both method and body.
                        method = "GET"
                        body = None
                    try:
                        current_url = await check_destination(urljoin(current_url, location))
                    except BlockedDestinationError as exc:
                        return _fail(
                            call_id, f"redirect target blocked: {exc}", "blocked_destination"
                        )
                    continue
                break
            status = response.status_code
            content_type = response.headers.get("content-type", "")
            final_url = str(response.url)

            has_body = method != "HEAD" and status not in (204, 304)
            if not has_body:
                raw, truncated = b"", False
            else:
                raw, truncated = await self._read_bounded(response, limits.max_response_bytes, context)

            binary = content_type.split(";")[0].strip().lower()
            is_text = not binary or any(marker in binary for marker in _TEXT_MARKERS)
            if is_text:
                text = raw.decode("utf-8", errors="replace")
            else:
                text = ""
            max_chars = int(context.extra.get("max_output_chars") or MAX_RESULT_CHARS)
            body_truncated = False
            if len(text) > max_chars:
                text = text[:max_chars]
                body_truncated = True

            lines = [
                f"HTTP {status}",
                f"url: {final_url}",
            ]
            if content_type:
                lines.append(f"content-type: {content_type}")
            if redirects:
                lines.append(f"redirects followed: {redirects}")
            if truncated:
                lines.append(f"[truncated: stopped after {limits.max_response_bytes} bytes]")
            lines.append("")
            if is_text:
                if body_truncated:
                    lines.append(f"[truncated: stopped after {max_chars} chars]")
                lines.append(text if text else "(empty body)")
            else:
                lines.append(
                    f"(binary response: {len(raw)} bytes read, content-type {content_type or 'unknown'}; "
                    "not decoded)"
                )
            return ToolResult(
                tool_call_id=call_id,
                name="http_request",
                content="\n".join(lines),
                ok=200 <= status < 400,
                error_code=None if 200 <= status < 400 else "http_error",
                metadata={
                    "status": status,
                    "url": final_url,
                    "content_type": content_type,
                    "bytes_read": len(raw),
                    "truncated": truncated or body_truncated,
                    "redirects": redirects,
                },
                truncated=truncated or body_truncated,
            )
        except asyncio.CancelledError:
            raise
        except httpx.TimeoutException as exc:
            return _fail(call_id, f"request timed out: {exc}", "io_error")
        except httpx.HTTPError as exc:
            return _fail(call_id, f"request failed: {exc}", "io_error")
        finally:
            if response is not None:
                await response.aclose()


def default_http_tools() -> list[Tool]:
    return [HttpRequestTool()]