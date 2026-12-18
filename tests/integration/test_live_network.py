"""Live network smoke test for the HTTP tool (opt-in).

Enabled with ``LOCAL_AGENT_LIVE=1``.  Skipped by default so the offline
suite never requires internet access.  Unlike the Basalt live tests,
this one needs *public* outbound HTTPS; the destination policy in
:mod:`tools.netpolicy` is what keeps the tool safe, so the smoke test
simply confirms a real public fetch streams and truncates correctly.

    LOCAL_AGENT_LIVE=1 .venv/bin/python -m pytest tests/integration/test_live_network.py
"""
from __future__ import annotations

import os
import socket
from pathlib import Path
from urllib.parse import urlparse

import pytest

from tools.http import HttpRequestTool
from tools.protocol import ToolContext

LIVE = os.environ.get("LOCAL_AGENT_LIVE") == "1"
LIVE_URL = os.environ.get("LOCAL_AGENT_LIVE_URL", "https://example.com/")

pytestmark = pytest.mark.skipif(
    not LIVE, reason="set LOCAL_AGENT_LIVE=1 to run live network tests"
)


def _dns_resolves(url: str) -> bool:
    """True when the destination host has working DNS resolution."""
    host = urlparse(url).hostname
    if not host:
        return False
    try:
        socket.getaddrinfo(host, None)
        return True
    except OSError:
        return False


requires_dns = pytest.mark.skipif(
    not _dns_resolves(LIVE_URL),
    reason="live network tests need DNS resolution for the target host",
)


def _ctx() -> ToolContext:
    return ToolContext(session_id="live", workspace=Path.cwd(), cancel_event=None)


@pytest.mark.anyio
@requires_dns
async def test_live_http_get_public_url():
    tool = HttpRequestTool()
    result = await tool.execute({"url": LIVE_URL, "_call_id": "c1"}, _ctx())
    assert result.ok, result.content
    assert result.metadata["status"] == 200
    assert result.metadata["bytes_read"] > 0
    assert not result.truncated


@pytest.mark.anyio
@requires_dns
async def test_live_http_truncation_respected():
    from tools.http import HttpLimits

    tool = HttpRequestTool(limits=HttpLimits(max_response_bytes=2048))
    result = await tool.execute({"url": LIVE_URL, "_call_id": "c1"}, _ctx())
    assert result.ok
    assert result.metadata["bytes_read"] <= 2048
    assert result.truncated


@pytest.mark.anyio
async def test_live_http_blocks_loopback():
    tool = HttpRequestTool()
    result = await tool.execute({"url": "http://127.0.0.1:9/", "_call_id": "c1"}, _ctx())
    assert not result.ok
    assert result.error_code == "blocked_destination"