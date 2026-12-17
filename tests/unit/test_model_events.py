"""Unit tests for provider-event normalization and response assembly."""
from __future__ import annotations

import pytest

from errors import ModelProtocolError
from model.client import assemble_response, normalize_model_event, normalize_model_events
from model.schemas import ModelEvent, ModelEventKind


def test_content_and_reasoning_order():
    evs = normalize_model_events(
        {"choices": [{"delta": {"reasoning_content": "hmm", "content": "hi"}}]}
    )
    assert [e.kind for e in evs] == [ModelEventKind.REASONING_DELTA, ModelEventKind.CONTENT_DELTA]
    assert evs[0].text == "hmm"
    assert evs[1].text == "hi"


def test_reasoning_alias():
    evs = normalize_model_events({"choices": [{"delta": {"reasoning": "r"}}]})
    assert evs[0].kind == ModelEventKind.REASONING_DELTA


def test_tool_call_fragments_preserve_index_and_id():
    p1 = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {"index": 0, "id": "call_abc", "function": {"name": "read_file", "arguments": '{"pa'}}
                    ]
                }
            }
        ]
    }
    p2 = {
        "choices": [
            {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'th": "x"}'}}]}}
        ]
    }
    evs = normalize_model_events(p1) + normalize_model_events(p2)
    assert all(e.kind == ModelEventKind.TOOL_CALL_DELTA for e in evs)
    assert evs[0].delta.index == evs[1].delta.index == 0
    assert evs[0].delta.call_id == "call_abc"
    assert evs[1].delta.call_id is None

    resp = assemble_response(evs)
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "read_file"
    assert resp.tool_calls[0].arguments == {"path": "x"}
    assert resp.tool_calls[0].id == "call_abc"


def test_multiple_tool_calls_sorted():
    p = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {"index": 1, "id": "b", "function": {"name": "t2", "arguments": "{}"}},
                        {"index": 0, "id": "a", "function": {"name": "t1", "arguments": "{}"}},
                    ]
                }
            }
        ]
    }
    resp = assemble_response(normalize_model_events(p))
    assert [c.name for c in resp.tool_calls] == ["t1", "t2"]


def test_finish_usage_timings():
    evs = normalize_model_events(
        {
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "junk": "x"},
            "timings": {"predicted_per_second": 42.5, "bad": "y"},
        }
    )
    finish = next(e for e in evs if e.kind == ModelEventKind.FINISH)
    usage = next(e for e in evs if e.kind == ModelEventKind.USAGE)
    timing = next(e for e in evs if e.kind == ModelEventKind.TIMING)
    assert finish.finish_reason == "stop"
    assert usage.usage == {"prompt_tokens": 10, "completion_tokens": 3}
    assert timing.timing == {"predicted_per_second": 42.5}


def test_error_payload():
    evs = normalize_model_events({"error": {"message": "boom"}})
    assert len(evs) == 1
    assert evs[0].kind == ModelEventKind.ERROR
    assert "boom" in evs[0].error


def test_missing_optional_fields_tolerated():
    # No usage/timing blocks: still valid.
    evs = normalize_model_events({"choices": [{"delta": {"content": "x"}}]})
    assert len(evs) == 1


def test_structurally_invalid_ignored():
    assert normalize_model_events("not a mapping") == []
    assert normalize_model_events({"choices": "nope"}) == []
    assert normalize_model_events({}) == []
    assert normalize_model_event({}) is None


def test_assemble_malformed_tool_args_raises():
    p = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {"index": 0, "id": "c", "function": {"name": "t", "arguments": "{bad"}}
                    ]
                }
            }
        ]
    }
    with pytest.raises(ModelProtocolError):
        assemble_response(normalize_model_events(p))


def test_assemble_missing_tool_name_raises():
    p = {
        "choices": [
            {"delta": {"tool_calls": [{"index": 0, "id": "c", "function": {"arguments": "{}"}}]}}
        ]
    }
    with pytest.raises(ModelProtocolError):
        assemble_response(normalize_model_events(p))


def test_assemble_error_event_raises():
    with pytest.raises(ModelProtocolError):
        assemble_response([ModelEvent(kind=ModelEventKind.ERROR, error="server died")])