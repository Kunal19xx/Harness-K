"""Unit tests for budget-aware context compaction (spec §8 step 4, §15)."""
from __future__ import annotations

from agent.context import (
    MIN_RECENT_MESSAGES,
    build_model_messages,
    compact_history,
    estimate_message_tokens,
)
from model.schemas import ChatMessage
from storage.sessions import Session


def msg(role: str, content: str, **kw) -> ChatMessage:
    return ChatMessage.create(role, content, **kw)


def assistant_with_tools(ids: list[str]) -> ChatMessage:
    return msg(
        "assistant",
        "calling tools",
        metadata={"tool_calls": [{"id": i, "type": "function"} for i in ids]},
    )


def make_session(messages: list[ChatMessage]) -> Session:
    session = Session(
        id="s1", title=None, created_at=0.0, updated_at=0.0,
        model=None, system_prompt_id=None, settings_json="{}",
    )
    session.messages = messages
    return session


def test_compact_no_op_under_budget():
    messages = [msg("user", "hi"), msg("assistant", "hello")]
    kept, omitted = compact_history(messages, budget_tokens=10_000)
    assert kept == messages
    assert omitted == 0


def test_compact_empty():
    kept, omitted = compact_history([], budget_tokens=100)
    assert kept == [] and omitted == 0


def test_compact_zero_budget_is_no_op():
    messages = [msg("user", "hi")]
    kept, omitted = compact_history(messages, budget_tokens=0)
    assert kept == messages and omitted == 0


def test_compact_drops_oldest_to_fit():
    big = "x" * 4000  # ~1005 tokens each
    messages = [msg("user", f"q{i} {big}") for i in range(6)]
    total = estimate_message_tokens(messages)
    budget = total // 2
    kept, omitted = compact_history(messages, budget, min_recent=2)
    assert omitted > 0
    assert estimate_message_tokens(kept) <= budget + 8  # + per-msg slack
    # newest messages are the ones kept
    assert kept[-1] is messages[-1]
    # session list untouched
    assert len(messages) == 6


def test_compact_keeps_min_recent_even_over_budget():
    messages = [msg("user", "y" * 4000) for i in range(10)]
    kept, omitted = compact_history(messages, budget_tokens=8)
    # tiny budget: the trailing recent window is kept regardless
    assert len(kept) == MIN_RECENT_MESSAGES
    assert omitted == 10 - MIN_RECENT_MESSAGES


def test_compact_never_orphans_tool_results():
    # assistant tool-call group must be dropped whole; a surviving tool
    # result always has its assistant in the kept list.
    messages = [
        msg("user", "do it"),
        assistant_with_tools(["call-1", "call-2"]),
        msg("tool", "r1", tool_call_id="call-1"),
        msg("tool", "r2", tool_call_id="call-2"),
        msg("assistant", "done"),
        msg("user", "again"),
        msg("assistant", "again done"),
    ]
    # tiny budget forces drops from the front
    kept, omitted = compact_history(messages, budget_tokens=20, min_recent=4)
    assert omitted > 0
    kept_tool_ids = {m.tool_call_id for m in kept if m.role == "tool"}
    kept_call_ids = {
        c["id"]
        for m in kept
        if m.role == "assistant" and m.metadata
        for c in (m.metadata.get("tool_calls") or [])
    }
    assert kept_tool_ids <= kept_call_ids
    # the first assistant+tool group was dropped whole
    assert kept[0].role == "assistant" and kept[0].content == "done"


def test_compact_drops_stray_tool_result():
    # a tool result whose assistant was already evicted is orphaned:
    # compact_history must not keep it alone.
    messages = [
        assistant_with_tools(["call-1"]),
        msg("tool", "r1", tool_call_id="call-1"),
        msg("user", "next"),
        msg("assistant", "reply"),
    ]
    kept, omitted = compact_history(messages, budget_tokens=10, min_recent=1)
    tool_ids = {m.tool_call_id for m in kept if m.role == "tool"}
    call_ids = {
        c["id"]
        for m in kept
        if m.role == "assistant" and m.metadata
        for c in (m.metadata.get("tool_calls") or [])
    }
    assert tool_ids <= call_ids
    assert omitted >= 1


# ---------- build_model_messages integration ----------


def test_build_model_messages_system_first_then_history():
    session = make_session([msg("user", "hi")])
    out = build_model_messages(session, "You are helpful.")
    assert out[0].role == "system"
    assert out[0].content == "You are helpful."
    assert [m.role for m in out[1:]] == ["user"]


def test_build_model_messages_no_budget_keeps_everything():
    messages = [msg("user", "x" * 4000) for i in range(6)]
    session = make_session(messages)
    out = build_model_messages(session, "sys")
    assert len(out) == 7  # system + 6


def test_build_model_messages_small_history_not_compacted():
    # histories at or below the recent window pass through untouched
    messages = [msg("user", "x" * 4000) for i in range(MIN_RECENT_MESSAGES)]
    session = make_session(messages)
    out = build_model_messages(session, "sys", budget=10)
    assert len(out) == 1 + MIN_RECENT_MESSAGES
    assert not any("compacted" in m.content for m in out)


def test_build_model_messages_budget_adds_marker_and_bounds():
    messages = [msg("user", "x" * 4000) for i in range(12)]
    session = make_session(messages)
    out = build_model_messages(session, "sys", budget=100)
    # marker records the omission
    marker = [m for m in out if m.role == "system" and "compacted" in m.content]
    assert len(marker) == 1
    assert "older message" in marker[0].content
    # history bounded (recent window) and session untouched
    history = [m for m in out if m.role != "system"]
    assert len(history) == MIN_RECENT_MESSAGES
    assert len(session.messages) == 12