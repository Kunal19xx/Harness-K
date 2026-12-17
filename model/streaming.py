"""SSE line/payload helpers for streaming chat completions (spec §6.2).

Tolerates fragmented records: incomplete lines are buffered by the caller's
line iterator, malformed JSON payloads are skipped, and the terminating
``data: [DONE]`` record ends the stream.
"""
from __future__ import annotations

import json
from typing import Any, AsyncIterator, Mapping

DATA_PREFIX = "data:"
DONE_SENTINEL = "[DONE]"


def extract_sse_payload(line: str) -> str | None:
    """Return the payload of an SSE ``data:`` line, else ``None``.

    Non-data lines (comments, event ids, retries, blank keep-alives) and
    the ``[DONE]`` sentinel yield ``None``.
    """
    line = line.strip()
    if not line.startswith(DATA_PREFIX):
        return None
    payload = line[len(DATA_PREFIX) :].strip()
    if not payload or payload == DONE_SENTINEL:
        return None
    return payload


async def iter_sse_payloads(lines: AsyncIterator[str]) -> AsyncIterator[Mapping[str, Any]]:
    """Decode SSE data lines into JSON objects, skipping malformed records."""
    async for line in lines:
        payload = extract_sse_payload(line)
        if payload is None:
            continue
        try:
            obj = json.loads(payload)
        except ValueError:
            # Fragmented or corrupt record: skip it and keep streaming.
            continue
        if isinstance(obj, Mapping):
            yield obj