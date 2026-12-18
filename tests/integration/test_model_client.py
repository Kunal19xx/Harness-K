"""Integration tests for the streaming model client against a mock server.

Uses httpx MockTransport; no network access required.  Verifies SSE
streaming, fragmentation tolerance, cancellation, error handling, and the
models/health endpoints (spec §6.2, §15).
"""
from __future__ import annotations

import asyncio

import httpx
import pytest

import model.client as client_mod
from errors import ModelProtocolError, ModelUnavailable
from model.schemas import ChatMessage, ModelEventKind


def sse_chunk(text: str) -> bytes:
    return f"data: {text}\n\n".encode()


@pytest.fixture
async def mock_server():
    state: dict = {"handler": None}

    def factory() -> httpx.AsyncClient:
        # Indirect through state["handler"] so tests can swap handlers on a
        # cached client.
        return httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: state["handler"](request))
        )

    client_mod.set_http_client_factory(factory)
    client_mod.configure_model_client("http://testserver")
    try:
        yield state
    finally:
        client_mod.set_http_client_factory(None)
        client_mod.configure_model_client(client_mod.DEFAULT_BASE_URL)
        await client_mod.close_model_client()


@pytest.mark.anyio
async def test_stream_full(mock_server):
    def handler(request):
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            text=(
                'data: {"choices": [{"delta": {"content": "Hel"}}]}\n\n'
                'data: {"choices": [{"delta": {"content": "lo"}}]}\n\n'
                'data: {"choices": [{"delta": {}, "finish_reason": "stop"}],'
                ' "usage": {"prompt_tokens": 5, "completion_tokens": 2}}\n\n'
                "data: [DONE]\n\n"
            ),
            headers={"content-type": "text/event-stream"},
        )

    mock_server["handler"] = handler
    messages = [ChatMessage.create("user", "hi")]
    events = [e async for e in client_mod.stream_chat_completion(messages, model="m")]

    content = "".join(e.text for e in events if e.kind == ModelEventKind.CONTENT_DELTA)
    assert content == "Hello"
    assert any(e.kind == ModelEventKind.FINISH and e.finish_reason == "stop" for e in events)
    usage = next(e.usage for e in events if e.kind == ModelEventKind.USAGE)
    assert usage == {"prompt_tokens": 5, "completion_tokens": 2}


@pytest.mark.anyio
async def test_stream_fragmented_records(mock_server):
    async def gen():
        yield b'data: {"choices": [{"delta": {"content": "a'
        yield b'b"}}]}\n\ndata: [DONE]\n\n'

    def handler(request):
        return httpx.Response(200, content=gen(), headers={"content-type": "text/event-stream"})

    mock_server["handler"] = handler
    events = [
        e
        async for e in client_mod.stream_chat_completion(
            [ChatMessage.create("user", "hi")], model="m"
        )
    ]
    content = "".join(e.text for e in events if e.kind == ModelEventKind.CONTENT_DELTA)
    assert content == "ab"


@pytest.mark.anyio
async def test_stop_event_breaks_stream_midway(mock_server):
    stop = asyncio.Event()

    async def gen():
        yield sse_chunk('{"choices": [{"delta": {"content": "0"}}]}')
        stop.set()
        yield sse_chunk('{"choices": [{"delta": {"content": "1"}}]}')
        yield sse_chunk('{"choices": [{"delta": {"content": "2"}}]}')

    def handler(request):
        return httpx.Response(200, content=gen())

    mock_server["handler"] = handler
    events = [
        e
        async for e in client_mod.stream_chat_completion(
            [ChatMessage.create("user", "hi")], model="m", stop_event=stop
        )
    ]
    content = "".join(e.text for e in events if e.kind == ModelEventKind.CONTENT_DELTA)
    assert content == "0"  # stopped before emitting the second delta


@pytest.mark.anyio
async def test_stop_event_stops_a_stalled_stream_promptly(mock_server):
    # Review #7: waiting for the next line is raced against stop_event, so a
    # stalled stream stops promptly instead of blocking until the next line.
    stop = asyncio.Event()

    async def gen():
        yield sse_chunk('{"choices": [{"delta": {"content": "0"}}]}')
        await asyncio.sleep(5)  # stall: no further lines for a long time
        yield sse_chunk('{"choices": [{"delta": {"content": "1"}}]}')

    def handler(request):
        return httpx.Response(200, content=gen())

    mock_server["handler"] = handler

    async def cancel_soon():
        await asyncio.sleep(0.1)  # let the first chunk stream, then cancel
        stop.set()

    cancel_task = asyncio.create_task(cancel_soon())

    async def collect():
        return [
            e
            async for e in client_mod.stream_chat_completion(
                [ChatMessage.create("user", "hi")], model="m", stop_event=stop
            )
        ]

    # If the race did not work this would block for the full 5s stall; the
    # wait_for turns that into a fast failure instead of a hang.
    events = await asyncio.wait_for(collect(), timeout=2)
    await cancel_task
    content = "".join(e.text for e in events if e.kind == ModelEventKind.CONTENT_DELTA)
    assert content == "0"


def test_finish_length_truncated_tool_call_reports_output_limit():
    # Review #8: a tool call cut off by the output-token limit must surface a
    # clear "output limit reached" error, not a bare JSON parse failure.
    from model.client import assemble_response
    from model.schemas import ModelEvent, ToolCallDelta

    events = [
        ModelEvent(
            kind=ModelEventKind.TOOL_CALL_DELTA,
            delta=ToolCallDelta(
                index=0,
                call_id="c1",
                name="read_file",
                arguments_fragment='{"path": "/tm',  # cut off mid-JSON
            ),
        ),
        ModelEvent(kind=ModelEventKind.FINISH, finish_reason="length"),
    ]
    with pytest.raises(ModelProtocolError) as exc_info:
        assemble_response(events)
    assert "output limit reached" in str(exc_info.value)


@pytest.mark.anyio
async def test_http_error_becomes_error_event(mock_server):
    def handler(request):
        return httpx.Response(500, text="boom")

    mock_server["handler"] = handler
    events = [
        e
        async for e in client_mod.stream_chat_completion(
            [ChatMessage.create("user", "hi")], model="m"
        )
    ]
    assert len(events) == 1
    assert events[0].kind == ModelEventKind.ERROR
    assert "500" in events[0].error


@pytest.mark.anyio
async def test_connect_error_raises_model_unavailable(mock_server):
    def handler(request):
        raise httpx.ConnectError("connection refused")

    mock_server["handler"] = handler
    with pytest.raises(ModelUnavailable):
        [
            e
            async for e in client_mod.stream_chat_completion(
                [ChatMessage.create("user", "hi")], model="m"
            )
        ]


@pytest.mark.anyio
async def test_list_models(mock_server):
    def handler(request):
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "m1"}, {"id": "m2", "owned_by": "x"}]})

    mock_server["handler"] = handler
    models = await client_mod.list_models()
    assert [m.id for m in models] == ["m1", "m2"]
    assert models[1].metadata["owned_by"] == "x"


@pytest.mark.anyio
async def test_list_models_malformed(mock_server):
    def handler(request):
        return httpx.Response(200, json={"unexpected": True})

    mock_server["handler"] = handler
    with pytest.raises(ModelProtocolError):
        await client_mod.list_models()


@pytest.mark.anyio
async def test_check_model_health(mock_server):
    def ok_handler(request):
        return httpx.Response(200, json={"data": [{"id": "m1"}]})

    mock_server["handler"] = ok_handler
    health = await client_mod.check_model_health(timeout=2.0)
    assert health.ok is True
    assert health.latency_seconds is not None

    def bad_handler(request):
        raise httpx.ConnectError("nope")

    mock_server["handler"] = bad_handler
    health = await client_mod.check_model_health(timeout=2.0)
    assert health.ok is False


@pytest.mark.anyio
async def test_messages_to_provider_includes_tool_fields():
    from model.client import messages_to_provider

    msgs = [
        ChatMessage.create("user", "q"),
        ChatMessage.create(
            "assistant",
            "",
            metadata={"tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        ),
        ChatMessage.create("tool", "result", tool_call_id="c1"),
    ]
    out = messages_to_provider(msgs)
    assert out[1]["tool_calls"][0]["id"] == "c1"
    assert out[2]["tool_call_id"] == "c1"

@pytest.mark.anyio
async def test_stream_disconnect_midstream_raises_model_unavailable(mock_server):
    """Spec §15: a server disconnect mid-stream surfaces as
    ModelUnavailable *after* the partial content already streamed, so the
    caller can preserve what arrived."""

    async def broken():
        yield sse_chunk('{"choices": [{"delta": {"content": "par"}}]}')
        raise httpx.ReadError("peer closed connection")

    def handler(request):
        return httpx.Response(
            200,
            content=broken(),
            headers={"content-type": "text/event-stream"},
        )

    mock_server["handler"] = handler
    events = []
    with pytest.raises(ModelUnavailable):
        async for ev in client_mod.stream_chat_completion(
            [ChatMessage.create("user", "hi")], model="m"
        ):
            events.append(ev)
    assert any(
        e.kind == ModelEventKind.CONTENT_DELTA and e.text == "par" for e in events
    ), "partial content before the disconnect was lost"
