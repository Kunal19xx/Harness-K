"""Unit tests for SSE line/payload handling (spec §6.2)."""
from __future__ import annotations

import pytest

from model.streaming import extract_sse_payload, iter_sse_payloads


def test_extract_sse_payload():
    assert extract_sse_payload('data: {"a": 1}') == '{"a": 1}'
    assert extract_sse_payload('data:{"a": 1}') == '{"a": 1}'
    assert extract_sse_payload("data: [DONE]") is None
    assert extract_sse_payload("data:   ") is None
    assert extract_sse_payload(": keepalive comment") is None
    assert extract_sse_payload("event: message") is None
    assert extract_sse_payload("") is None


@pytest.mark.anyio
async def test_iter_skips_malformed_and_stops_at_done():
    async def lines():
        yield ": ping"
        yield 'data: {"ok": 1}'
        yield "data: {broken json"
        yield "data: [DONE]"
        yield 'data: {"never": true}'  # after DONE: caller stops, but be safe

    out = [p async for p in iter_sse_payloads(lines())]
    assert out == [{"ok": 1}, {"never": True}]


@pytest.mark.anyio
async def test_iter_ignores_non_mapping_payloads():
    async def lines():
        yield "data: [1, 2, 3]"
        yield 'data: {"ok": true}'

    out = [p async for p in iter_sse_payloads(lines())]
    assert out == [{"ok": True}]