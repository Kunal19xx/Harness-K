"""Cross-turn structural bounds (review test gap: memory-leak/RSS test).

Raw RSS assertions are flaky on shared CI runners (the process carries the
whole Textual/httpx import surface), so this checks the structural
invariants that would actually cause an unbounded leak across turns:

* per-run registry (``agent.loop._ACTIVE_RUNS``) is empty after each turn;
* asyncio tasks do not accumulate across turns;
* the session history grows by exactly the scripted amount (nothing else
  is retained per turn);
* every turn completes.
"""
from __future__ import annotations

import asyncio
import json
import time

import pytest

import agent.loop as loop_mod
from agent.loop import run_agent
from agent.state import AgentConfig
from model.schemas import ModelEvent, ModelEventKind, ToolCallDelta
from storage.sessions import Session


def make_session() -> Session:
    return Session(
        id="s-bounds",
        title=None,
        created_at=time.time(),
        updated_at=time.time(),
        model="test-model",
        system_prompt_id=None,
        settings_json="{}",
    )


def install_alternating_stream(monkeypatch):
    """Even calls request one read_file call; odd calls answer with text."""
    state = {"n": 0}

    async def fake(
        messages, model="", tools=None, temperature=None, max_tokens=None, stop_event=None
    ):
        n = state["n"]
        state["n"] += 1
        if stop_event is not None and stop_event.is_set():
            return
        if n % 2 == 0:
            yield ModelEvent(
                kind=ModelEventKind.TOOL_CALL_DELTA,
                delta=ToolCallDelta(
                    index=0,
                    call_id=f"call-{n}",
                    name="read_file",
                    arguments_fragment=json.dumps({"path": "README.md"}),
                ),
            )
            yield ModelEvent(kind=ModelEventKind.FINISH, finish_reason="tool_calls")
        else:
            yield ModelEvent(kind=ModelEventKind.CONTENT_DELTA, text="done")
            yield ModelEvent(kind=ModelEventKind.FINISH, finish_reason="stop")

    monkeypatch.setattr(loop_mod, "stream_chat_completion", fake)
    return state


@pytest.fixture()
def workspace(tmp_path):
    (tmp_path / "README.md").write_text("# Workspace\nhello\n")
    return tmp_path


@pytest.mark.anyio
async def test_repeated_turns_do_not_accumulate_run_state(monkeypatch, workspace):
    install_alternating_stream(monkeypatch)
    config = AgentConfig(
        max_steps=5,
        max_tool_calls=10,
        approval_mode="ask",
        enabled_tools=["read_file"],
    )
    session = make_session()
    turns = 10

    baseline_tasks = {t for t in asyncio.all_tasks() if not t.done()}
    for i in range(turns):
        cancel = asyncio.Event()
        result = await run_agent(
            session,
            f"prompt {i}",
            config,
            None,
            cancel,
            workspace=workspace,
        )
        assert result.status == "completed", result.error
        # Per-run state is released after every turn.
        assert loop_mod._ACTIVE_RUNS == {}
        # Each turn contributes exactly: user + assistant(tool_calls) +
        # tool result + assistant(answer) = 4 messages.
        assert len(session.messages) == 4 * (i + 1)
        # No task accumulation beyond the baseline.
        live = {t for t in asyncio.all_tasks() if not t.done()} - baseline_tasks
        assert not live, f"tasks leaked after turn {i}: {live}"

    # The persisted shape stays coherent: every assistant tool_calls group
    # is answered.
    answered = {m.tool_call_id for m in session.messages if m.role == "tool"}
    for m in session.messages:
        if m.role == "assistant" and m.metadata and m.metadata.get("tool_calls"):
            assert {c["id"] for c in m.metadata["tool_calls"]} <= answered
