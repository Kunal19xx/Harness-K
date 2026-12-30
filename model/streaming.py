"""SSE line/payload helpers for streaming chat completions (spec §6.2).

Tolerates fragmented records: incomplete lines are buffered by the caller's
line iterator, malformed JSON payloads are skipped, and the terminating
``data: [DONE]`` record ends the stream.
"""
from __future__ import annotations

import asyncio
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


async def iter_sse_payloads(
    lines: AsyncIterator[str], stop_event: asyncio.Event | None = None
) -> AsyncIterator[Mapping[str, Any]]:
    """Decode SSE data lines into JSON objects, skipping malformed records.

    When ``stop_event`` is provided, waiting for the next line is raced
    against it, so a stalled stream stops promptly instead of blocking until
    the next SSE line arrives (review #7).  Without ``stop_event`` the
    behaviour is identical to before.
    """
    ait = lines.__aiter__()
    line_task: asyncio.Future | None = None
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            if stop_event is None:
                try:
                    line = await ait.__anext__()
                except StopAsyncIteration:
                    return
            else:
                line_task = asyncio.ensure_future(ait.__anext__())
                stop_task = asyncio.ensure_future(stop_event.wait())
                done, _ = await asyncio.wait(
                    {line_task, stop_task}, return_when=asyncio.FIRST_COMPLETED
                )
                if stop_task in done:
                    # Cancellation requested while waiting for the next line.
                    line_task.cancel()
                    await asyncio.gather(line_task, return_exceptions=True)
                    line_task = None
                    return
                stop_task.cancel()
                await asyncio.gather(stop_task, return_exceptions=True)
                try:
                    line = line_task.result()
                except StopAsyncIteration:
                    return
                finally:
                    line_task = None
                if stop_event.is_set():
                    return  # stop fired around the same time the line arrived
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
    finally:
        # If the consumer abandons the generator (break, aclose, or an
        # exception upstream), a pending ``__anext__`` fetch must still be
        # cancelled and retrieved, or asyncio logs "Task exception was
        # never retrieved" when the connection later drops.
        if line_task is not None and not line_task.done():
            line_task.cancel()
            await asyncio.gather(line_task, return_exceptions=True)
