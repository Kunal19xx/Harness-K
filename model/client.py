"""Async Basalt (OpenAI-compatible) model client (spec §6.2).

One shared ``httpx.AsyncClient`` connection pool serves all requests.
Cancellation closes the streamed response promptly: ``stop_event`` stops
between chunks cooperatively, while task cancellation (or ``asyncio``
shutdown) closes the HTTP response via the stream context manager.

Endpoint configuration is process-level (``configure_model_client``) so the
public signatures in spec §6.2 stay stable; tests may inject clients via
``set_http_client_factory``.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any, AsyncIterator, Callable, Mapping, Sequence

import httpx

from errors import ModelProtocolError, ModelUnavailable
from model.schemas import (
    ChatMessage,
    HealthStatus,
    ModelEvent,
    ModelEventKind,
    ModelInfo,
    ModelResponse,
    ModelTool,
    ToolCallDelta,
)
from model.streaming import iter_sse_payloads

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_REQUEST_TIMEOUT = 900.0


class _Settings:
    base_url: str = DEFAULT_BASE_URL
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT


_settings = _Settings()
_client: httpx.AsyncClient | None = None
_client_factory: Callable[[], httpx.AsyncClient] | None = None


def configure_model_client(base_url: str | None = None, request_timeout: float | None = None) -> None:
    """Set endpoint defaults used by the streaming client."""
    if base_url:
        _settings.base_url = base_url.rstrip("/")
    if request_timeout is not None:
        _settings.request_timeout = float(request_timeout)


def set_http_client_factory(factory: Callable[[], httpx.AsyncClient] | None) -> None:
    """Override client construction (used by tests); None restores default."""
    global _client_factory
    _client_factory = factory


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is not None and not _client.is_closed:
        return _client
    if _client_factory is not None:
        _client = _client_factory()
    else:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(_settings.request_timeout, connect=10.0),
            # Review optimization #11: bound the pool — one model stream at a
            # time plus a little headroom; never an unbounded connection set.
            limits=httpx.Limits(max_connections=2),
        )
    return _client


async def close_model_client() -> None:
    """Close the shared connection pool (application shutdown)."""
    global _client
    if _client is not None and not _client.is_closed:
        await _client.aclose()
    _client = None


def messages_to_provider(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    """Convert canonical chat messages to provider message dicts."""
    out: list[dict[str, Any]] = []
    for m in messages:
        entry: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.role == "tool" and m.tool_call_id:
            entry["tool_call_id"] = m.tool_call_id
        tool_calls = m.metadata.get("tool_calls")
        if tool_calls:
            entry["tool_calls"] = tool_calls
        out.append(entry)
    return out


def normalize_model_events(payload: Mapping[str, Any]) -> list[ModelEvent]:
    """Convert one decoded provider event into zero or more internal events.

    Ignores harmless unknown fields, rejects structurally invalid events,
    and preserves tool-call indices and identifiers across fragments.
    """
    out: list[ModelEvent] = []
    if not isinstance(payload, Mapping):
        return out

    error = payload.get("error")
    if error is not None:
        if isinstance(error, Mapping):
            text = error.get("message") or "server error"
        else:
            text = str(error)
        out.append(ModelEvent(kind=ModelEventKind.ERROR, error=str(text)))
        return out

    choices = payload.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, Mapping):
                continue
            delta = choice.get("delta")
            if isinstance(delta, Mapping):
                reasoning = delta.get("reasoning_content")
                if not isinstance(reasoning, str):
                    reasoning = delta.get("reasoning")
                if isinstance(reasoning, str) and reasoning:
                    out.append(ModelEvent(kind=ModelEventKind.REASONING_DELTA, text=reasoning))
                content = delta.get("content")
                if isinstance(content, str) and content:
                    out.append(ModelEvent(kind=ModelEventKind.CONTENT_DELTA, text=content))
                tool_calls = delta.get("tool_calls")
                if isinstance(tool_calls, list):
                    for tc in tool_calls:
                        if not isinstance(tc, Mapping):
                            continue
                        fn = tc.get("function")
                        fn = fn if isinstance(fn, Mapping) else {}
                        index = tc.get("index")
                        if not isinstance(index, int) or isinstance(index, bool):
                            index = 0
                        call_id = tc.get("id")
                        name = fn.get("name")
                        args = fn.get("arguments")
                        out.append(
                            ModelEvent(
                                kind=ModelEventKind.TOOL_CALL_DELTA,
                                delta=ToolCallDelta(
                                    index=index,
                                    call_id=call_id if isinstance(call_id, str) else None,
                                    name=name if isinstance(name, str) else None,
                                    arguments_fragment=args if isinstance(args, str) else "",
                                ),
                            )
                        )
            finish = choice.get("finish_reason")
            if isinstance(finish, str) and finish:
                out.append(ModelEvent(kind=ModelEventKind.FINISH, finish_reason=finish))

    usage = payload.get("usage")
    if isinstance(usage, Mapping):
        clean = {
            k: v
            for k, v in usage.items()
            if isinstance(v, int) and not isinstance(v, bool)
        }
        if clean:
            out.append(ModelEvent(kind=ModelEventKind.USAGE, usage=clean))

    timings = payload.get("timings")
    if isinstance(timings, Mapping):
        clean_t: dict[str, float] = {}
        for k, v in timings.items():
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                clean_t[str(k)] = float(v)
        if clean_t:
            out.append(ModelEvent(kind=ModelEventKind.TIMING, timing=clean_t))

    return out


def normalize_model_event(payload: Mapping[str, Any]) -> ModelEvent | None:
    """Single-event view of :func:`normalize_model_events` (first event)."""
    events = normalize_model_events(payload)
    return events[0] if events else None


def assemble_response(events: Sequence[ModelEvent]) -> ModelResponse:
    """Assemble streamed events into one response, joining tool-call fragments.

    Raises :class:`errors.ModelProtocolError` if a tool call's arguments are
    not valid JSON once the stream ends.
    """
    response = ModelResponse()
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    fragments: dict[int, dict[str, Any]] = {}

    for ev in events:
        if ev.kind == ModelEventKind.CONTENT_DELTA:
            content_parts.append(ev.text)
        elif ev.kind == ModelEventKind.REASONING_DELTA:
            reasoning_parts.append(ev.text)
        elif ev.kind == ModelEventKind.TOOL_CALL_DELTA and ev.delta is not None:
            d = ev.delta
            slot = fragments.setdefault(d.index, {"id": None, "name": None, "args": []})
            if d.call_id:
                slot["id"] = d.call_id
            if d.name:
                slot["name"] = d.name
            slot["args"].append(d.arguments_fragment)
        elif ev.kind == ModelEventKind.FINISH:
            response.finish_reason = ev.finish_reason
        elif ev.kind == ModelEventKind.USAGE:
            response.usage = ev.usage
        elif ev.kind == ModelEventKind.TIMING:
            response.timing = ev.timing
        elif ev.kind == ModelEventKind.ERROR:
            raise ModelProtocolError(ev.error or "server reported an error")

    from tools.protocol import ToolCall  # local import keeps module deps flat

    for index in sorted(fragments):
        slot = fragments[index]
        raw = "".join(slot["args"]).strip()
        try:
            arguments = json.loads(raw) if raw else {}
        except ValueError as exc:
            if response.finish_reason == "length":
                # Review #8: the stream hit the output-token limit, so the tool
                # call arguments were cut off mid-JSON.  Report that explicitly
                # instead of a bare "not valid JSON" protocol error.
                raise ModelProtocolError(
                    "output limit reached: the response was truncated, so the "
                    "tool call arguments are incomplete"
                ) from exc
            raise ModelProtocolError(
                "tool call arguments were not valid JSON", debug_detail=str(exc)
            ) from exc
        if not isinstance(arguments, dict):
            raise ModelProtocolError("tool call arguments were not a JSON object")
        call_id = slot["id"] or f"call_{index}"
        name = slot["name"] or ""
        if not name:
            raise ModelProtocolError("tool call stream never delivered a tool name")
        response.tool_calls.append(ToolCall(id=call_id, name=name, arguments=arguments))

    response.content = "".join(content_parts)
    response.reasoning = "".join(reasoning_parts)
    return response


async def list_models(base_url: str | None = None, timeout: float = 3.0) -> list[ModelInfo]:
    """Query the OpenAI-compatible models endpoint.

    Connection errors and malformed responses are recoverable service
    errors (raised as :class:`ModelUnavailable` / :class:`ModelProtocolError`).
    """
    url = (base_url or _settings.base_url).rstrip("/") + "/v1/models"
    try:
        client = _get_client()
        response = await client.get(url, timeout=timeout)
        response.raise_for_status()
        data = response.json()
    except httpx.HTTPError as exc:
        raise ModelUnavailable(debug_detail=str(exc)) from exc
    except ValueError as exc:
        raise ModelProtocolError("models endpoint returned malformed JSON", debug_detail=str(exc)) from exc

    items = data.get("data") if isinstance(data, Mapping) else None
    if not isinstance(items, list):
        raise ModelProtocolError("models endpoint returned no data list")
    out: list[ModelInfo] = []
    for item in items:
        if isinstance(item, Mapping) and isinstance(item.get("id"), str):
            out.append(
                ModelInfo(
                    id=item["id"],
                    metadata={k: v for k, v in item.items() if k != "id"},
                )
            )
    return out


async def check_model_health(timeout: float = 2.0) -> HealthStatus:
    """Lightweight reachability check; never triggers inference."""
    started = time.monotonic()
    try:
        models = await list_models(timeout=timeout)
    except ModelUnavailable as exc:
        return HealthStatus(ok=False, detail=exc.user_message)
    except ModelProtocolError:
        return HealthStatus(ok=False, detail="malformed models response")
    return HealthStatus(
        ok=True,
        detail=f"{len(models)} model(s)",
        latency_seconds=time.monotonic() - started,
    )


async def stream_chat_completion(
    messages: Sequence[ChatMessage],
    model: str,
    tools: Sequence[ModelTool] | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    stop_event: asyncio.Event | None = None,
) -> AsyncIterator[ModelEvent]:
    """Stream one chat completion, yielding normalized model events.

    Transport failures raise :class:`ModelUnavailable`; HTTP error status
    and server-reported errors are yielded as ``ERROR`` events so partial
    content already streamed is preserved by the caller.
    """
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages_to_provider(messages),
        "stream": True,
        # Review optimization #10: ask the server to emit a usage chunk so
        # token accounting arrives reliably (standard OpenAI field).
        "stream_options": {"include_usage": True},
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if tools:
        payload["tools"] = [t.to_openai() for t in tools]

    url = _settings.base_url.rstrip("/") + "/v1/chat/completions"
    client = _get_client()
    try:
        async with client.stream(
            "POST", url, json=payload, headers={"Accept": "text/event-stream"}
        ) as response:
            if response.status_code != 200:
                await response.aread()
                yield ModelEvent(
                    kind=ModelEventKind.ERROR, error=f"HTTP {response.status_code}"
                )
                return
            # iter_sse_payloads races the next-line fetch against stop_event,
            # so a stalled stream stops promptly (review #7).
            async for event in iter_sse_payloads(response.aiter_lines(), stop_event):
                for normalized in normalize_model_events(event):
                    yield normalized
    except httpx.HTTPError as exc:
        raise ModelUnavailable(debug_detail=str(exc)) from exc