"""Step 2 integration tests: the agent loop with a fake model client.

The loop's only provider dependency is ``stream_chat_completion``; these
tests monkeypatch it with scripted event streams so the full
turn → tool → continuation path runs offline.
"""
from __future__ import annotations

import asyncio
import json
import time

import pytest

import agent.loop as loop_mod
from agent.loop import (
    AgentStep,
    ToolActivity,
    cancel_agent_run,
    execute_tool_calls,
    run_agent,
    should_continue,
)
from agent.state import AgentConfig, AgentState
from model.schemas import ChatMessage, ModelEvent, ModelEventKind, ModelResponse, ToolCallDelta
from permissions.approval import ApprovalResult, set_approval_handler
from permissions.policy import PermissionPolicy
from storage.sessions import Session
from tools.filesystem import default_filesystem_tools
from tools.protocol import Tool, ToolCall, ToolContext, ToolResult, ToolSpec
from tools.registry import ToolRegistry, register_tool


def make_session() -> Session:
    return Session(
        id="s-test",
        title=None,
        created_at=time.time(),
        updated_at=time.time(),
        model="test-model",
        system_prompt_id=None,
        settings_json="{}",
    )


def content_events(text: str) -> list[ModelEvent]:
    return [
        ModelEvent(kind=ModelEventKind.CONTENT_DELTA, text=text),
        ModelEvent(kind=ModelEventKind.FINISH, finish_reason="stop"),
    ]


def tool_call_events(name: str, arguments: dict, call_id: str = "call-1") -> list[ModelEvent]:
    return [
        ModelEvent(
            kind=ModelEventKind.TOOL_CALL_DELTA,
            delta=ToolCallDelta(
                index=0,
                call_id=call_id,
                name=name,
                arguments_fragment=json.dumps(arguments),
            ),
        ),
        ModelEvent(kind=ModelEventKind.FINISH, finish_reason="tool_calls"),
    ]


def install_fake_stream(monkeypatch, scripted: list[list[ModelEvent]]):
    """Scripted responses; the last one repeats if more steps occur."""
    state = {"n": 0, "calls": 0}

    async def fake(
        messages,
        model="",
        tools=None,
        temperature=None,
        max_tokens=None,
        stop_event=None,
    ):
        state["calls"] += 1
        i = min(state["n"], len(scripted) - 1)
        state["n"] += 1
        for ev in scripted[i]:
            if stop_event is not None and stop_event.is_set():
                return
            yield ev

    monkeypatch.setattr(loop_mod, "stream_chat_completion", fake)
    return state


def make_config(**kw) -> AgentConfig:
    base = dict(
        max_steps=5,
        max_tool_calls=10,
        max_parallel_tools=2,
        tool_timeout_seconds=5.0,
        approval_mode="ask",
        enabled_tools=["read_file", "list_directory", "search_files"],
    )
    base.update(kw)
    return AgentConfig(**base)


@pytest.fixture()
def workspace(tmp_path):
    (tmp_path / "README.md").write_text("# Workspace\nhello\n")
    (tmp_path / "code.py").write_text("x = 1\n")
    return tmp_path


class TestShouldContinue:
    def test_complete_without_tool_calls(self):
        response = ModelResponse(content="done")
        decision = should_continue(AgentState.start("r"), make_config(), response)
        assert decision.action == "complete"

    def test_max_steps(self):
        # M-03: at the step limit the loop does not fail — it makes one
        # final tools-disabled summary request (STOP_SUMMARIZE).
        state = AgentState.start("r")
        state.step = 3
        response = ModelResponse()
        response.tool_calls = [ToolCall("c", "read_file")]
        decision = should_continue(state, make_config(max_steps=3), response)
        assert decision.action == "summarize"
        assert "max_steps" in decision.reason

    def test_max_tool_calls(self):
        state = AgentState.start("r")
        state.tool_calls = 9
        response = ModelResponse()
        response.tool_calls = [ToolCall(f"c{i}", "read_file") for i in range(3)]
        decision = should_continue(state, make_config(max_tool_calls=10), response)
        assert decision.action == "stop"
        assert "max_tool_calls" in decision.reason


class TestRunAgent:
    @pytest.mark.anyio
    async def test_single_step_completion(self, monkeypatch, workspace):
        install_fake_stream(monkeypatch, [content_events("all done")])
        session = make_session()
        emitted = []
        result = await run_agent(
            session,
            "hi",
            make_config(),
            emitted.append,
            asyncio.Event(),
            workspace=workspace,
        )
        assert result.status == "completed"
        assert result.content == "all done"
        assert result.steps == 1
        assert result.tool_calls == 0
        roles = [m.role for m in session.messages]
        assert roles == ["user", "assistant"]
        assert session.messages[-1].content == "all done"
        assert any(isinstance(e, ModelEvent) for e in emitted)

    @pytest.mark.anyio
    async def test_tool_call_then_final(self, monkeypatch, workspace):
        install_fake_stream(
            monkeypatch,
            [
                tool_call_events("read_file", {"path": "README.md"}),
                content_events("read it"),
            ],
        )
        session = make_session()
        emitted = []
        result = await run_agent(
            session,
            "look",
            make_config(),
            emitted.append,
            asyncio.Event(),
            workspace=workspace,
        )
        assert result.status == "completed"
        assert result.content == "read it"
        assert result.tool_calls == 1
        roles = [m.role for m in session.messages]
        assert roles == ["user", "assistant", "tool", "assistant"]
        tool_msg = session.messages[2]
        assert tool_msg.metadata["ok"] is True
        assert "Workspace" in tool_msg.content
        activities = [e for e in emitted if isinstance(e, ToolActivity)]
        assert activities[0].status == "running"
        assert any(a.status == "ok" for a in activities)
        steps = [e for e in emitted if isinstance(e, AgentStep)]
        assert [s.step for s in steps] == [1, 2]

    @pytest.mark.anyio
    async def test_extra_roots_reach_the_tool_context(self, monkeypatch, workspace, tmp_path):
        # §6: run_agent passes the configured read/write roots through to
        # the ToolContext, so an absolute path inside a read root works.
        extra = tmp_path / "extra"
        extra.mkdir()
        (extra / "data.py").write_text("DATA = 42\n")
        install_fake_stream(
            monkeypatch,
            [
                tool_call_events("read_file", {"path": str(extra / "data.py")}),
                content_events("read the extra root"),
            ],
        )
        session = make_session()
        result = await run_agent(
            session,
            "look",
            make_config(),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
            read_roots=[extra],
        )
        assert result.status == "completed"
        tool_msg = next(m for m in session.messages if m.role == "tool")
        assert tool_msg.metadata["ok"] is True
        assert "DATA = 42" in tool_msg.content

    @pytest.mark.anyio
    async def test_absolute_path_outside_roots_denied(self, monkeypatch, workspace):
        # §6: without the root configured, an absolute path is denied by the
        # resolver (the argument validator no longer rejects leading slashes).
        install_fake_stream(
            monkeypatch,
            [
                tool_call_events("read_file", {"path": "/etc/passwd"}),
                content_events("denied"),
            ],
        )
        session = make_session()
        result = await run_agent(
            session,
            "look",
            make_config(),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
        )
        assert result.status == "completed"
        tool_msg = next(m for m in session.messages if m.role == "tool")
        assert tool_msg.metadata["ok"] is False
        assert tool_msg.metadata["error_code"] == "path_denied"

    @pytest.mark.anyio
    async def test_python_profile_gated_by_config(self, monkeypatch, workspace):
        # §7: workspace-python is only allowed when [sandbox].python_profile
        # is on.  A down sandbox check keeps the test from spawning bwrap.
        from config_loader.loader import SandboxConfig
        from sandbox.bubblewrap import SandboxCheck

        down = SandboxCheck(bwrap_available=False, probe_ok=False, notes=("test",))

        install_fake_stream(
            monkeypatch,
            [
                tool_call_events(
                    "run_command",
                    {"command": "true", "profile": "workspace-python"},
                ),
                content_events("ok"),
            ],
        )
        session = make_session()
        await run_agent(
            session,
            "run",
            make_config(approval_mode="auto", enabled_tools=["run_command"]),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
            sandbox_config=SandboxConfig(python_profile=False),
            sandbox_check=down,
        )
        tool_msg = next(m for m in session.messages if m.role == "tool")
        assert tool_msg.metadata["ok"] is False
        # The profile gate fires before any sandbox capability check.
        assert "not allowed" in tool_msg.content

        # With the flag on, the profile passes the gate; the down-sandbox
        # check then fails closed (proving the gate, without spawning bwrap).
        install_fake_stream(
            monkeypatch,
            [
                tool_call_events(
                    "run_command",
                    {"command": "true", "profile": "workspace-python"},
                    call_id="c2",
                ),
                content_events("ok"),
            ],
        )
        session2 = make_session()
        await run_agent(
            session2,
            "run",
            make_config(approval_mode="auto", enabled_tools=["run_command"]),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
            sandbox_config=SandboxConfig(python_profile=True),
            sandbox_check=down,
        )
        tool_msg2 = next(m for m in session2.messages if m.role == "tool")
        assert tool_msg2.metadata["ok"] is False
        assert tool_msg2.metadata["error_code"] == "sandbox_unavailable"

    @pytest.mark.anyio
    async def test_unknown_tool_not_executed(self, monkeypatch, workspace):
        install_fake_stream(
            monkeypatch,
            [
                tool_call_events("run_shell_command", {"cmd": "rm -rf /"}, call_id="c-x"),
                content_events("ok, moving on"),
            ],
        )
        session = make_session()
        result = await run_agent(
            session,
            "danger",
            make_config(),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
        )
        assert result.status == "completed"
        tool_msg = next(m for m in session.messages if m.role == "tool")
        assert tool_msg.metadata["ok"] is False
        assert "unknown tool" in tool_msg.content

    @pytest.mark.anyio
    async def test_invalid_arguments_rejected(self, monkeypatch, workspace):
        install_fake_stream(
            monkeypatch,
            [
                tool_call_events("read_file", {"path": "../etc/passwd"}),
                content_events("no"),
            ],
        )
        session = make_session()
        result = await run_agent(
            session,
            "escape",
            make_config(),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
        )
        assert result.status == "completed"
        tool_msg = next(m for m in session.messages if m.role == "tool")
        assert tool_msg.metadata["ok"] is False
        assert "invalid arguments" in tool_msg.content

    @pytest.mark.anyio
    async def test_max_steps_limit(self, monkeypatch, workspace):
        # M-03: hitting the step limit while the model still wants tools
        # completes the turn with a warning after one final tools-disabled
        # summary request — instead of failing it.
        install_fake_stream(
            monkeypatch,
            [
                tool_call_events("read_file", {"path": "README.md"}),
                content_events("summary of progress"),
            ],
        )
        session = make_session()
        result = await run_agent(
            session,
            "loop",
            make_config(max_steps=1),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
        )
        assert result.status == "completed"
        assert "max_steps" in (result.warning or "")
        assert result.error is None
        assert result.content == "summary of progress"
        assert result.tool_calls == 0  # never got to execute

    @pytest.mark.anyio
    async def test_step_limit_triggers_tools_disabled_summary_request(
        self, monkeypatch, workspace
    ):
        # M-03: the final request carries no tools and appends the summary
        # system note to the end of the model messages.
        seen: list[dict] = []
        calls = {"n": 0}

        async def fake(
            messages,
            model="",
            tools=None,
            temperature=None,
            max_tokens=None,
            stop_event=None,
        ):
            calls["n"] += 1
            seen.append({"tools": tools, "messages": list(messages)})
            events = (
                tool_call_events("read_file", {"path": "README.md"})
                if calls["n"] == 1
                else content_events("progress summary")
            )
            for ev in events:
                yield ev

        monkeypatch.setattr(loop_mod, "stream_chat_completion", fake)
        session = make_session()
        result = await run_agent(
            session,
            "loop",
            make_config(max_steps=1),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
        )
        assert result.status == "completed"
        assert result.content == "progress summary"
        assert "max_steps" in (result.warning or "")
        assert len(seen) == 2
        assert seen[0]["tools"] is not None
        assert seen[1]["tools"] is None  # tools disabled for the summary
        last_msg = seen[1]["messages"][-1]
        assert last_msg.role == "system"
        assert "step limit has been reached" in last_msg.content

    @pytest.mark.anyio
    async def test_repeated_identical_calls_stop(self, monkeypatch, workspace):
        install_fake_stream(
            monkeypatch, [tool_call_events("read_file", {"path": "README.md"})]
        )
        session = make_session()
        result = await run_agent(
            session,
            "loop",
            make_config(max_steps=10, max_repeated_identical_calls=2),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
        )
        assert result.status == "failed"
        assert "repeated identical call" in (result.error or "")
        assert result.tool_calls == 2  # two executed; M-02: the third gets a
        # synthetic error, the fourth (identical again) fails the turn

    @pytest.mark.anyio
    async def test_first_identical_repeat_returns_synthetic_error(self, monkeypatch, workspace):
        # M-02: the first identical-call violation hands the model a
        # synthetic tool error instead of killing the turn; the model can
        # then change approach and answer.
        install_fake_stream(
            monkeypatch,
            [
                tool_call_events("read_file", {"path": "README.md"}),
                tool_call_events("read_file", {"path": "README.md"}),
                tool_call_events("read_file", {"path": "README.md"}),
                content_events("changed approach"),
            ],
        )
        session = make_session()
        result = await run_agent(
            session,
            "loop",
            make_config(max_steps=10, max_repeated_identical_calls=2),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
        )
        assert result.status == "completed"
        assert result.content == "changed approach"
        assert result.tool_calls == 2  # only the first two executed
        synthetic = [
            m
            for m in session.messages
            if m.role == "tool" and "was NOT executed" in m.content
        ]
        assert len(synthetic) == 1
        assert synthetic[0].metadata["ok"] is False
        assert synthetic[0].metadata["error_code"] == "repeated_call"

    @pytest.mark.anyio
    async def test_successful_write_resets_repeat_counters(self, monkeypatch, workspace):
        # M-02: reading the same file before and after editing it is a
        # legitimate repeat — a successful state-changing (medium/high
        # risk) call resets the identical-call counters.
        install_fake_stream(
            monkeypatch,
            [
                tool_call_events("read_file", {"path": "README.md"}, call_id="r1"),
                tool_call_events("read_file", {"path": "README.md"}, call_id="r2"),
                tool_call_events(
                    "write_file", {"path": "note.txt", "content": "hi"}, call_id="w1"
                ),
                tool_call_events("read_file", {"path": "README.md"}, call_id="r3"),
                tool_call_events("read_file", {"path": "README.md"}, call_id="r4"),
                content_events("done"),
            ],
        )
        session = make_session()
        result = await run_agent(
            session,
            "loop",
            make_config(
                max_steps=10,
                max_repeated_identical_calls=2,
                approval_mode="auto",
                enabled_tools=["read_file", "list_directory", "search_files", "write_file"],
            ),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
        )
        assert result.status == "completed"
        assert result.content == "done"
        assert result.tool_calls == 5  # r1, r2, w1, r3, r4 — none synthetic
        assert not any(
            m.role == "tool" and "was NOT executed" in m.content
            for m in session.messages
        )

    @pytest.mark.anyio
    async def test_aggregate_limit_reports_concrete_numbers(self, monkeypatch, workspace):
        # Review #11: hitting the aggregate tool-output budget reports the
        # concrete counts instead of a bare message.
        install_fake_stream(
            monkeypatch, [tool_call_events("read_file", {"path": "README.md"})]
        )
        session = make_session()
        result = await run_agent(
            session,
            "loop",
            make_config(max_steps=10, max_aggregate_tool_output_chars=1),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
        )
        assert result.status == "failed"
        assert "aggregate tool output limit reached" in (result.error or "")
        assert ">" in (result.error or "")  # reports "N > limit characters"

    @pytest.mark.anyio
    async def test_stop_after_tool_call_closes_orphan_group(self, monkeypatch, workspace):
        """Review #9/#10: stopping after the assistant requested a tool call
        but before results were appended must not leave an unanswered
        ``tool_calls`` group in the session (providers reject that shape on
        the next request).  A synthetic, explicitly-cancelled result closes it.
        """
        install_fake_stream(
            monkeypatch,
            [
                tool_call_events("read_file", {"path": "README.md"}, call_id="c-orphan"),
                content_events("summary"),
            ],
        )
        session = make_session()
        result = await run_agent(
            session,
            "loop",
            make_config(max_steps=1),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
        )
        # M-03: the turn now completes (with warning) after closing the
        # orphan group and one summary request.
        assert result.status == "completed"
        assert result.tool_calls == 0  # the call never executed
        synthetic = [
            m
            for m in session.messages
            if m.role == "tool" and m.tool_call_id == "c-orphan"
        ]
        assert len(synthetic) == 1
        last = synthetic[0]
        assert last.metadata.get("synthetic") is True
        assert last.metadata.get("ok") is False
        # History is provider-coherent: every assistant tool_call is answered.
        for i, m in enumerate(session.messages):
            if m.role == "assistant" and m.metadata.get("tool_calls"):
                answered = {
                    x.tool_call_id for x in session.messages[i + 1 :] if x.role == "tool"
                }
                assert all(c["id"] in answered for c in m.metadata["tool_calls"])

    @pytest.mark.anyio
    async def test_cancel_before_start(self, monkeypatch, workspace):
        install_fake_stream(monkeypatch, [content_events("never")])
        session = make_session()
        cancel = asyncio.Event()
        cancel.set()
        result = await run_agent(
            session, "hi", make_config(), lambda e: None, cancel, workspace=workspace
        )
        assert result.status == "cancelled"
        assert result.steps == 0

    @pytest.mark.anyio
    async def test_cancel_agent_run_unknown_id(self):
        assert await cancel_agent_run("no-such-run") is False

    @pytest.mark.anyio
    async def test_model_error_fails_turn(self, monkeypatch, workspace):
        async def fake(messages, **kw):
            yield ModelEvent(kind=ModelEventKind.ERROR, error="upstream exploded")

        monkeypatch.setattr(loop_mod, "stream_chat_completion", fake)
        session = make_session()
        result = await run_agent(
            session, "hi", make_config(), lambda e: None, asyncio.Event(), workspace=workspace
        )
        assert result.status == "failed"
        assert "upstream exploded" in (result.error or "")

    @pytest.mark.anyio
    async def test_approval_required_fails_closed(self, monkeypatch, workspace):
        """Write tools require approval; with no approval handler registered
        the action must fail closed (denied) instead of executing."""
        set_approval_handler(None)  # isolate from any previously-set handler

        class WriteTool(Tool):
            def spec(self):
                return ToolSpec(
                    name="write_file",
                    description="Write a file.",
                    parameters={
                        "type": "object",
                        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                        "required": ["path", "content"],
                    },
                    risk="medium",
                    group="filesystem",
                )

            async def execute(self, arguments, context):
                raise AssertionError("must not execute without approval")

        registry = ToolRegistry()
        register_tool(registry, WriteTool())

        for tool in default_filesystem_tools():
            register_tool(registry, tool)

        policy = PermissionPolicy(approval_mode="ask", known_tools=frozenset(registry.names()))
        result = await execute_tool_calls(
            [ToolCall("c1", "write_file", {"path": "a.txt", "content": "x"})],
            registry,
            policy,
        )
        assert len(result) == 1
        assert not result[0].ok
        # No handler -> fail closed as a denial (not a timeout).
        assert result[0].error_code == "approval_denied"


class TestApprovalFlow:
    """Spec §6.12: approval applies to the exact action; timeout denies;
    only an explicit approval lets the tool execute."""

    class WriteTool(Tool):
        executed = False

        def spec(self):
            return ToolSpec(
                name="write_file",
                description="Write a file.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"],
                },
                risk="medium",
                group="filesystem",
            )

        async def execute(self, arguments, context):
            TestApprovalFlow.WriteTool.executed = True
            return ToolResult(tool_call_id="", name="write_file", content="written", ok=True)

    def _setup(self):
        TestApprovalFlow.WriteTool.executed = False
        registry = ToolRegistry()
        register_tool(registry, TestApprovalFlow.WriteTool())
        for tool in default_filesystem_tools():
            register_tool(registry, tool)
        policy = PermissionPolicy(approval_mode="ask", known_tools=frozenset(registry.names()))
        return registry, policy

    @pytest.mark.anyio
    async def test_approval_granted_executes(self, workspace):
        registry, policy = self._setup()

        async def handler(request):
            # The request must carry the exact action being approved.
            assert request.tool_name == "write_file"
            assert request.arguments["path"] == "a.txt"
            return ApprovalResult(approved=True)

        set_approval_handler(handler)
        try:
            result = await execute_tool_calls(
                [ToolCall("c1", "write_file", {"path": "a.txt", "content": "x"})],
                registry,
                policy,
            )
        finally:
            set_approval_handler(None)
        assert result[0].ok
        assert TestApprovalFlow.WriteTool.executed

    @pytest.mark.anyio
    async def test_approval_denied_does_not_execute(self, workspace):
        registry, policy = self._setup()

        async def handler(request):
            return ApprovalResult(approved=False, reason="denied by user")

        set_approval_handler(handler)
        try:
            result = await execute_tool_calls(
                [ToolCall("c1", "write_file", {"path": "a.txt", "content": "x"})],
                registry,
                policy,
            )
        finally:
            set_approval_handler(None)
        assert not result[0].ok
        assert result[0].error_code == "approval_denied"
        assert not TestApprovalFlow.WriteTool.executed

    @pytest.mark.anyio
    async def test_cancel_during_approval_closes_tool_calls(self, monkeypatch, workspace):
        """Review #5/#40: cancelling the run task while an approval is pending
        (the Esc / Ctrl+Q path) must not leave the assistant's tool_calls
        unanswered in the session — the group is closed with a synthetic
        cancelled result and the cancellation propagates."""
        install_fake_stream(
            monkeypatch,
            [tool_call_events("write_file", {"path": "a.txt", "content": "x"})],
        )
        session = make_session()
        config = make_config(approval_mode="ask", enabled_tools=["write_file"])
        policy = PermissionPolicy(
            approval_mode="ask", known_tools=frozenset(["write_file"])
        )
        started = asyncio.Event()

        async def blocking_handler(request):
            started.set()
            await asyncio.sleep(3600)  # cancelled while pending
            return ApprovalResult(approved=True)

        set_approval_handler(blocking_handler)
        try:
            task = asyncio.create_task(
                run_agent(
                    session,
                    "write a.txt",
                    config,
                    None,
                    asyncio.Event(),
                    policy=policy,
                    workspace=workspace,
                )
            )
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            set_approval_handler(None)

        # The assistant tool-call group must be answered, not orphaned.
        groups = [
            m
            for m in session.messages
            if m.role == "assistant" and m.metadata and m.metadata.get("tool_calls")
        ]
        assert groups, "expected an assistant message with tool_calls"
        answered = {m.tool_call_id for m in session.messages if m.role == "tool"}
        for a in groups:
            call_ids = {c["id"] for c in a.metadata["tool_calls"]}
            assert call_ids <= answered
        synth = [m for m in session.messages if m.role == "tool"]
        assert synth and "cancelled" in synth[-1].content.lower()

    @pytest.mark.anyio
    async def test_approval_state_drift_after_preview_fails_call(self, workspace):
        """Review #20: when the tool's state fingerprint changes between the
        approval preview and the post-approval re-check, the approved action
        must NOT execute (the displayed diff is stale)."""
        registry = ToolRegistry()
        drift = {"n": 0}

        class DriftTool(Tool):
            executed = False

            def spec(self):
                return ToolSpec(
                    name="write_file",
                    description="Write a file.",
                    parameters={
                        "type": "object",
                        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                        "required": ["path", "content"],
                    },
                    risk="medium",
                    group="filesystem",
                )

            async def state_fingerprint(self, arguments, context):
                drift["n"] += 1
                # First capture: pre-approval state; re-check: external drift.
                return "fp-before" if drift["n"] == 1 else "fp-after"

            async def execute(self, arguments, context):
                DriftTool.executed = True
                return ToolResult(tool_call_id="", name="write_file", content="written", ok=True)

        register_tool(registry, DriftTool())
        policy = PermissionPolicy(
            approval_mode="ask", known_tools=frozenset(registry.names())
        )

        async def handler(request):
            return ApprovalResult(approved=True)

        set_approval_handler(handler)
        try:
            result = await execute_tool_calls(
                [ToolCall("c1", "write_file", {"path": "a.txt", "content": "x"})],
                registry,
                policy,
            )
        finally:
            set_approval_handler(None)
        assert not result[0].ok
        assert result[0].error_code == "state_changed"
        assert not DriftTool.executed

    @pytest.mark.anyio
    async def test_state_binding_tool_fails_closed_when_fingerprint_unavailable(self, workspace):
        """Review #2: a tool that binds state but cannot produce a fingerprint
        must fail closed rather than write over unverified state."""
        registry = ToolRegistry()

        class UnverifiableWrite(Tool):
            executed = False
            state_binding = True  # declares it binds state ...

            def spec(self):
                return ToolSpec(
                    name="write_file",
                    description="Write a file.",
                    parameters={
                        "type": "object",
                        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                        "required": ["path", "content"],
                    },
                    risk="medium",
                    group="filesystem",
                )

            async def state_fingerprint(self, arguments, context):
                return None  # ... but fingerprinting is unavailable

            async def execute(self, arguments, context):
                UnverifiableWrite.executed = True
                return ToolResult(tool_call_id="", name="write_file", content="written", ok=True)

        register_tool(registry, UnverifiableWrite())
        policy = PermissionPolicy(approval_mode="ask", known_tools=frozenset(registry.names()))

        async def handler(request):
            return ApprovalResult(approved=True)

        set_approval_handler(handler)
        try:
            result = await execute_tool_calls(
                [ToolCall("c1", "write_file", {"path": "a.txt", "content": "x"})],
                registry,
                policy,
            )
        finally:
            set_approval_handler(None)
        # Fails closed before the approval prompt even appears.
        assert not result[0].ok
        assert result[0].error_code == "state_unverified"
        assert not UnverifiableWrite.executed

    @pytest.mark.anyio
    async def test_non_binding_tool_with_none_fingerprint_is_not_failed_closed(self, workspace):
        """Review #2: the fail-closed rule keys on the ``state_binding``
        capability flag.  A tool that does not bind state proceeds even when
        its fingerprint is None — the flag distinguishes 'should-bind-but-
        failed' from 'does-not-bind'."""
        registry = ToolRegistry()

        class NonBindingMedium(Tool):
            executed = False
            # state_binding defaults to False — this tool does not bind.

            def spec(self):
                return ToolSpec(
                    name="medium_write",
                    description="A medium-risk action that does not bind state.",
                    parameters={
                        "type": "object",
                        "properties": {"x": {"type": "string"}},
                        "required": ["x"],
                    },
                    risk="medium",
                    group="filesystem",
                )

            async def state_fingerprint(self, arguments, context):
                return None  # base behavior: no state to bind

            async def execute(self, arguments, context):
                NonBindingMedium.executed = True
                return ToolResult(tool_call_id="", name="medium_write", content="done", ok=True)

        register_tool(registry, NonBindingMedium())
        policy = PermissionPolicy(approval_mode="ask", known_tools=frozenset(registry.names()))

        async def handler(request):
            return ApprovalResult(approved=True)

        set_approval_handler(handler)
        try:
            result = await execute_tool_calls(
                [ToolCall("c1", "medium_write", {"x": "1"})],
                registry,
                policy,
            )
        finally:
            set_approval_handler(None)
        # Medium risk -> ASK in ask mode; approved; runs despite None fingerprint.
        assert result[0].ok
        assert NonBindingMedium.executed

    @pytest.mark.anyio
    async def test_approval_timeout_denies(self, workspace):
        registry, policy = self._setup()

        async def handler(request):
            await asyncio.sleep(30)  # never decides in time
            return ApprovalResult(approved=True)

        set_approval_handler(handler)
        try:
            result = await execute_tool_calls(
                [ToolCall("c1", "write_file", {"path": "a.txt", "content": "x"})],
                registry,
                policy,
                approval_timeout_seconds=0.2,
            )
        finally:
            set_approval_handler(None)
        assert not result[0].ok
        assert result[0].error_code == "approval_timeout"
        assert not TestApprovalFlow.WriteTool.executed

    @pytest.mark.anyio
    async def test_approval_cancelled_denies(self, workspace):
        registry, policy = self._setup()

        async def handler(request):
            await asyncio.sleep(30)
            return ApprovalResult(approved=True)

        cancel = asyncio.Event()
        set_approval_handler(handler)
        try:
            # Cancel shortly after the approval wait begins.
            task = asyncio.create_task(
                execute_tool_calls(
                    [ToolCall("c1", "write_file", {"path": "a.txt", "content": "x"})],
                    registry,
                    policy,
                    approval_timeout_seconds=30,
                    context=ToolContext(session_id="", workspace=workspace, cancel_event=cancel),
                )
            )
            await asyncio.sleep(0.1)
            cancel.set()
            result = await task
        finally:
            set_approval_handler(None)
        assert not result[0].ok
        assert result[0].error_code == "approval_denied"
        assert not TestApprovalFlow.WriteTool.executed


class TestExecuteToolCalls:
    def _registry(self):
        registry = ToolRegistry()
        for tool in default_filesystem_tools():
            register_tool(registry, tool)
        return registry

    @pytest.mark.anyio
    async def test_order_preserved(self, workspace):
        registry = self._registry()
        policy = PermissionPolicy(known_tools=frozenset(registry.names()))
        calls = [
            ToolCall("c1", "read_file", {"path": "README.md"}),
            ToolCall("c2", "read_file", {"path": "code.py"}),
        ]
        results = await execute_tool_calls(
            calls,
            registry,
            policy,
            context=ToolContext(session_id="s", workspace=workspace),
        )
        assert [r.tool_call_id for r in results] == ["c1", "c2"]
        assert all(r.ok for r in results)

    @pytest.mark.anyio
    async def test_parallel_used_only_for_safe_tools(self, workspace):
        class SlowTool(Tool):
            def spec(self):
                return ToolSpec(
                    name="slow_read",
                    description="Slow but safe.",
                    parameters={"type": "object", "properties": {}},
                    risk="low",
                    group="filesystem",
                    parallel_safe=True,
                )

            async def execute(self, arguments, context):
                await asyncio.sleep(0.05)
                return ToolResult(tool_call_id="", name="slow_read", content="ok", ok=True)

        registry = self._registry()
        register_tool(registry, SlowTool())
        policy = PermissionPolicy(known_tools=frozenset(registry.names()))
        calls = [ToolCall(f"c{i}", "slow_read", {}) for i in range(4)]
        started = time.monotonic()
        results = await execute_tool_calls(
            calls,
            registry,
            policy,
            max_parallel=4,
            context=ToolContext(session_id="s", workspace=workspace),
        )
        elapsed = time.monotonic() - started
        assert len(results) == 4
        assert elapsed < 0.15  # parallel, not 4×0.05 sequential

    @pytest.mark.anyio
    async def test_timeout_produces_structured_error(self, workspace):
        class Hang(Tool):
            def spec(self):
                return ToolSpec(
                    name="hang_read",
                    description="Hangs.",
                    parameters={"type": "object", "properties": {}},
                    risk="low",
                    group="filesystem",
                )

            async def execute(self, arguments, context):
                await asyncio.sleep(10)
                return ToolResult(tool_call_id="", name="hang_read", content="", ok=True)

        registry = self._registry()
        register_tool(registry, Hang())
        policy = PermissionPolicy(known_tools=frozenset(registry.names()))
        attempts = {"n": 0}
        original = Hang.execute

        async def counting_execute(self, arguments, context):
            attempts["n"] += 1
            return await original(self, arguments, context)

        Hang.execute = counting_execute
        try:
            results = await execute_tool_calls(
                [ToolCall("c1", "hang_read", {})],
                registry,
                policy,
                timeout_seconds=0.05,
                context=ToolContext(session_id="s", workspace=workspace),
            )
        finally:
            Hang.execute = original
        assert not results[0].ok
        assert results[0].error_code == "timeout"
        assert attempts["n"] == 2  # low risk: one retry

    @pytest.mark.anyio
    async def test_tool_exception_becomes_structured_error(self, workspace):
        class Boom(Tool):
            def spec(self):
                return ToolSpec(
                    name="boom_read",
                    description="Explodes.",
                    parameters={"type": "object", "properties": {}},
                    risk="low",
                    group="filesystem",
                )

            async def execute(self, arguments, context):
                raise RuntimeError("secret internal detail")

        registry = self._registry()
        register_tool(registry, Boom())
        policy = PermissionPolicy(known_tools=frozenset(registry.names()))
        results = await execute_tool_calls(
            [ToolCall("c1", "boom_read", {})],
            registry,
            policy,
            context=ToolContext(session_id="s", workspace=workspace),
        )
        assert not results[0].ok
        assert results[0].error_code == "tool_error"
        assert "secret internal detail" not in results[0].content

    @pytest.mark.anyio
    async def test_central_output_cap_bounds_tool_results(self, workspace):
        # Review #30: max_output_chars is enforced centrally in
        # execute_tool_calls, so even a tool without its own cap is bounded.
        class Big(Tool):
            def spec(self):
                return ToolSpec(
                    name="big_read",
                    description="Returns a lot of text.",
                    parameters={"type": "object", "properties": {}},
                    risk="low",
                    group="filesystem",
                    parallel_safe=True,
                )

            async def execute(self, arguments, context):
                return ToolResult(tool_call_id="", name="big_read", content="x" * 5000, ok=True)

        registry = self._registry()
        register_tool(registry, Big())
        policy = PermissionPolicy(known_tools=frozenset(registry.names()))
        context = ToolContext(session_id="s", workspace=workspace)
        context.extra["max_output_chars"] = 100
        results = await execute_tool_calls(
            [ToolCall("c1", "big_read", {})],
            registry,
            policy,
            context=context,
        )
        assert len(results) == 1
        assert results[0].content.startswith("x" * 100)
        assert "[truncated: tool output exceeded 100 characters]" in results[0].content
        assert len(results[0].content) < 5000
        # Review finding #3: the central cap must set the truncated flag so
        # the UI and message metadata agree with what was actually cut.
        assert results[0].truncated is True

    @pytest.mark.anyio
    async def test_secret_shapes_redacted_from_tool_results(self, workspace):
        # Spec §14: credential shapes embedded in tool output are redacted
        # before the result is returned — hence before it is persisted or
        # projected into model context.
        class Leaky(Tool):
            def spec(self):
                return ToolSpec(
                    name="leaky_read",
                    description="Returns text containing credentials.",
                    parameters={"type": "object", "properties": {}},
                    risk="low",
                    group="filesystem",
                    parallel_safe=True,
                )

            async def execute(self, arguments, context):
                return ToolResult(
                    tool_call_id="",
                    name="leaky_read",
                    content=(
                        "openai sk-abcdefghijklmnopqrstuvwx\n"
                        "github ghp_abcdefghijklmnopqrstuvwxyz\n"
                        "aws AKIAIOSFODNN7EXAMPLE"
                    ),
                    ok=True,
                )

        registry = self._registry()
        register_tool(registry, Leaky())
        policy = PermissionPolicy(known_tools=frozenset(registry.names()))
        context = ToolContext(session_id="s", workspace=workspace)
        results = await execute_tool_calls(
            [ToolCall("c1", "leaky_read", {})],
            registry,
            policy,
            context=context,
        )
        content = results[0].content
        assert "sk-abcdefghijklmnopqrstuvwx" not in content
        assert "ghp_abcdefghijklmnopqrstuvwxyz" not in content
        assert "AKIAIOSFODNN7EXAMPLE" not in content
        assert content.count("<redacted>") == 3

    @pytest.mark.anyio
    async def test_ordinary_code_round_trips_unchanged(self, workspace):
        # Review regression: tool output that is ordinary source code must
        # round-trip unchanged.  The broad key/value redaction used to turn
        # `token = next(it)` into `token = <redacted>`, which the model then
        # copied into edit_file/write_file and corrupted the user's file.
        class CodeRead(Tool):
            def spec(self):
                return ToolSpec(
                    name="code_read",
                    description="Returns source code.",
                    parameters={"type": "object", "properties": {}},
                    risk="low",
                    group="filesystem",
                    parallel_safe=True,
                )

            async def execute(self, arguments, context):
                return ToolResult(
                    tool_call_id="",
                    name="code_read",
                    content="token = next(it)\npassword: str\ntokens = []\n",
                    ok=True,
                )

        registry = self._registry()
        register_tool(registry, CodeRead())
        policy = PermissionPolicy(known_tools=frozenset(registry.names()))
        context = ToolContext(session_id="s", workspace=workspace)
        results = await execute_tool_calls(
            [ToolCall("c1", "code_read", {})],
            registry,
            policy,
            context=context,
        )
        assert results[0].content == "token = next(it)\npassword: str\ntokens = []\n"
        assert "<redacted>" not in results[0].content


class TestStep4FileModification:
    """Spec §6.6/§16 Phase 4: full turns that modify files through the
    approval flow — the prompt carries a diff preview, approval writes,
    denial leaves the workspace untouched."""

    EDIT_TOOLS = ["read_file", "list_directory", "search_files", "write_file", "edit_file", "apply_patch"]

    @pytest.mark.anyio
    async def test_write_file_approval_with_diff_preview(self, monkeypatch, workspace):
        install_fake_stream(
            monkeypatch,
            [
                tool_call_events(
                    "write_file",
                    {"path": "notes.txt", "content": "created by the agent\n"},
                ),
                content_events("done"),
            ],
        )
        session = make_session()
        emitted = []
        captured = {}

        async def handler(request):
            captured["request"] = request
            return ApprovalResult(approved=True)

        set_approval_handler(handler)
        try:
            result = await run_agent(
                session,
                "write notes",
                make_config(enabled_tools=self.EDIT_TOOLS),
                emitted.append,
                asyncio.Event(),
                workspace=workspace,
            )
        finally:
            set_approval_handler(None)
        assert result.status == "completed"
        assert (workspace / "notes.txt").read_text() == "created by the agent\n"
        # The approval request carried the exact action and a diff preview.
        request = captured["request"]
        assert request.tool_name == "write_file"
        assert request.arguments["path"] == "notes.txt"
        assert request.preview is not None
        assert "+created by the agent" in request.preview
        # The UI saw the pending-approval status before execution.
        activities = [e for e in emitted if isinstance(e, ToolActivity)]
        assert any(a.status == "awaiting_approval" for a in activities)
        # The tool result message reports success.
        tool_msg = next(m for m in session.messages if m.role == "tool")
        assert tool_msg.metadata["ok"] is True

    @pytest.mark.anyio
    async def test_denied_write_leaves_workspace_untouched(self, monkeypatch, workspace):
        install_fake_stream(
            monkeypatch,
            [
                tool_call_events(
                    "write_file", {"path": "denied.txt", "content": "nope"}
                ),
                content_events("understood"),
            ],
        )
        session = make_session()

        async def handler(request):
            return ApprovalResult(approved=False, reason="denied by user")

        set_approval_handler(handler)
        try:
            result = await run_agent(
                session,
                "write",
                make_config(enabled_tools=self.EDIT_TOOLS),
                lambda e: None,
                asyncio.Event(),
                workspace=workspace,
            )
        finally:
            set_approval_handler(None)
        assert result.status == "completed"
        assert not (workspace / "denied.txt").exists()
        tool_msg = next(m for m in session.messages if m.role == "tool")
        assert tool_msg.metadata["ok"] is False
        assert tool_msg.metadata["error_code"] == "approval_denied"

    @pytest.mark.anyio
    async def test_edit_file_turn(self, monkeypatch, workspace):
        install_fake_stream(
            monkeypatch,
            [
                tool_call_events(
                    "edit_file",
                    {"path": "code.py", "old_text": "x = 1", "new_text": "x = 2"},
                ),
                content_events("edited"),
            ],
        )
        session = make_session()
        captured = {}

        async def handler(request):
            captured["request"] = request
            return ApprovalResult(approved=True)

        set_approval_handler(handler)
        try:
            result = await run_agent(
                session,
                "bump",
                make_config(enabled_tools=self.EDIT_TOOLS),
                lambda e: None,
                asyncio.Event(),
                workspace=workspace,
            )
        finally:
            set_approval_handler(None)
        assert result.status == "completed"
        assert (workspace / "code.py").read_text() == "x = 2\n"
        assert captured["request"].preview is not None
        assert "-x = 1" in captured["request"].preview

    @pytest.mark.anyio
    async def test_auto_mode_edit_without_prompt(self, monkeypatch, workspace):
        install_fake_stream(
            monkeypatch,
            [
                tool_call_events(
                    "edit_file",
                    {"path": "code.py", "old_text": "x = 1", "new_text": "x = 3"},
                ),
                content_events("edited"),
            ],
        )
        session = make_session()

        async def handler(request):  # pragma: no cover - must not be called
            raise AssertionError("auto mode must not prompt")

        set_approval_handler(handler)
        try:
            result = await run_agent(
                session,
                "bump",
                make_config(enabled_tools=self.EDIT_TOOLS, approval_mode="auto"),
                lambda e: None,
                asyncio.Event(),
                workspace=workspace,
            )
        finally:
            set_approval_handler(None)
        assert result.status == "completed"
        assert (workspace / "code.py").read_text() == "x = 3\n"


def make_skill_root(tmp_path, name="demo", instructions="SKILL-INSTRUCTIONS-XYZ", tools=(), enabled=True):
    """Build a skill root directory with one valid skill."""
    root = tmp_path / "skillroot"
    d = root / name
    d.mkdir(parents=True)
    tools_toml = ""
    if tools:
        tools_toml = "tools = [" + ", ".join(f'"{t}"' for t in tools) + "]\n"
    (d / "SKILL.toml").write_text(
        f'name = "{name}"\n'
        'version = "1.0.0"\n'
        'description = "demo skill"\n'
        'entry_instruction = "instructions.md"\n'
        f"enabled = {str(enabled).lower()}\n"
        f"{tools_toml}"
    )
    (d / "instructions.md").write_text(instructions)
    return root


def install_recording_stream(monkeypatch, scripted):
    """Like install_fake_stream but records the request arguments."""
    recorded = {"messages": [], "tools": None}
    state = {"n": 0}

    async def fake(
        messages, model="", tools=None, temperature=None, max_tokens=None, stop_event=None
    ):
        recorded["messages"] = list(messages)
        recorded["tools"] = tools
        i = min(state["n"], len(scripted) - 1)
        state["n"] += 1
        for ev in scripted[i]:
            yield ev

    monkeypatch.setattr(loop_mod, "stream_chat_completion", fake)
    return recorded


class TestStep5Skills:
    """Spec §6.11/§16 Phase 5: selected skills compose into the system
    prompt; failures degrade gracefully; skills never grant tools."""

    @pytest.mark.anyio
    async def test_enabled_skill_instructions_join_system_prompt(self, monkeypatch, workspace, tmp_path):
        root = make_skill_root(tmp_path)
        recorded = install_recording_stream(monkeypatch, [content_events("done")])
        session = make_session()
        config = make_config(enabled_skills=["demo"])
        result = await run_agent(
            session,
            "hello",
            config,
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
            skill_roots=[root],
        )
        assert result.status == "completed"
        system_msg = recorded["messages"][0]
        assert system_msg.role == "system"
        assert "SKILL-INSTRUCTIONS-XYZ" in system_msg.content
        assert "# Skill: demo" in system_msg.content

    @pytest.mark.anyio
    async def test_missing_skill_degrades_gracefully(self, monkeypatch, workspace, tmp_path):
        root = make_skill_root(tmp_path)
        recorded = install_recording_stream(monkeypatch, [content_events("done")])
        session = make_session()
        config = make_config(enabled_skills=["ghost"])
        result = await run_agent(
            session,
            "hello",
            config,
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
            skill_roots=[root],
        )
        assert result.status == "completed"
        assert "SKILL-INSTRUCTIONS-XYZ" not in recorded["messages"][0].content

    @pytest.mark.anyio
    async def test_auto_select_picks_relevant_skill(self, monkeypatch, workspace, tmp_path):
        root = make_skill_root(
            tmp_path,
            name="code-review",
            instructions="REVIEW-INSTRUCTIONS",
        )
        recorded = install_recording_stream(monkeypatch, [content_events("done")])
        session = make_session()
        config = make_config()  # no explicit selection
        result = await run_agent(
            session,
            "please review my code changes",
            config,
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
            skill_roots=[root],
            skill_auto_select=True,
        )
        assert result.status == "completed"
        assert "REVIEW-INSTRUCTIONS" in recorded["messages"][0].content

    @pytest.mark.anyio
    async def test_auto_select_off_by_default(self, monkeypatch, workspace, tmp_path):
        root = make_skill_root(tmp_path, name="code-review", instructions="REVIEW-INSTRUCTIONS")
        recorded = install_recording_stream(monkeypatch, [content_events("done")])
        session = make_session()
        result = await run_agent(
            session,
            "please review my code changes",
            make_config(),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
            skill_roots=[root],
            # skill_auto_select defaults to False
        )
        assert result.status == "completed"
        assert "REVIEW-INSTRUCTIONS" not in recorded["messages"][0].content

    @pytest.mark.anyio
    async def test_auto_select_skips_disabled_skill(self, monkeypatch, workspace, tmp_path):
        """A disabled manifest never consumes an auto-select slot, even
        when it is the top lexical match (spec §6.11, §18)."""
        root = make_skill_root(
            tmp_path,
            name="code-review",
            instructions="DISABLED-SKILL-INSTRUCTIONS",
            enabled=False,
        )
        recorded = install_recording_stream(monkeypatch, [content_events("done")])
        session = make_session()
        result = await run_agent(
            session,
            "please review my code changes",
            make_config(),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
            skill_roots=[root],
            skill_auto_select=True,
        )
        assert result.status == "completed"
        assert "DISABLED-SKILL-INSTRUCTIONS" not in recorded["messages"][0].content

    @pytest.mark.anyio
    async def test_skills_never_add_tools(self, monkeypatch, workspace, tmp_path):
        root = make_skill_root(
            tmp_path,
            instructions="TOOL-SUGGESTION-MARKER",
            tools=("run_command", "browse_web"),
        )
        recorded = install_recording_stream(monkeypatch, [content_events("done")])
        session = make_session()
        config = make_config(enabled_skills=["demo"])
        result = await run_agent(
            session,
            "hello",
            config,
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
            skill_roots=[root],
        )
        assert result.status == "completed"
        tool_names = {t.name for t in (recorded["tools"] or [])}
        assert "run_command" not in tool_names
        assert "browse_web" not in tool_names
        # The skill instructions still appear, but only inside the
        # (untrusted-labelled) skill section.
        assert "TOOL-SUGGESTION-MARKER" in recorded["messages"][0].content


class TestStep6Network:
    """Spec §6.9/§6.10/§16 Phase 6: HTTP and browser tools are gated by
    the [tools] config, network destinations fail closed, approvals
    follow the risk policy, and per-turn network resources are released
    at turn end (RAM discipline)."""

    HTTP_CONFIG_TOOLS = ["read_file", "list_directory", "search_files", "http_request"]
    BROWSER_TOOLS = [
        "browser_open",
        "browser_click",
        "browser_type",
        "browser_extract",
        "browser_close",
    ]

    @staticmethod
    def _mock_http_client(handler=None):
        import httpx

        def default_handler(request):
            return httpx.Response(200, text="mock body", headers={"content-type": "text/plain"})

        return httpx.AsyncClient(
            transport=httpx.MockTransport(handler or default_handler)
        )

    @pytest.mark.anyio
    async def test_network_tools_hidden_by_default(self, monkeypatch, workspace):
        from config_loader.loader import ToolsConfig

        recorded = install_recording_stream(monkeypatch, [content_events("done")])
        session = make_session()
        result = await run_agent(
            session,
            "hi",
            # http_request is *requested* in enabled_tools, but the [tools]
            # gate (ToolsConfig() default = off) must keep it unregistered.
            make_config(enabled_tools=self.HTTP_CONFIG_TOOLS),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
            tools_config=ToolsConfig(),  # stock: http/browser off
        )
        assert result.status == "completed"
        names = {t.name for t in (recorded["tools"] or [])}
        assert "http_request" not in names
        assert not names.intersection(self.BROWSER_TOOLS)

    def test_p11_browser_http_imported_lazily(self):
        # P-11: agent.loop must not import the browser/http tool modules at
        # module level — they are only loaded when default_registry sees
        # the flag on.  Checked in a fresh interpreter because other tests
        # may have imported them already.
        import subprocess
        import sys

        code = (
            "import sys\n"
            "import agent.loop\n"
            "agent.loop.default_registry()\n"
            "assert 'tools.browser' not in sys.modules, 'browser imported eagerly'\n"
            "assert 'tools.http' not in sys.modules, 'http imported eagerly'\n"
            "from config_loader.loader import ToolsConfig\n"
            "reg = agent.loop.default_registry(ToolsConfig(http=True, browser=True))\n"
            "assert 'tools.browser' in sys.modules\n"
            "assert 'tools.http' in sys.modules\n"
            "assert reg is not None\n"
            "print('lazy-imports-ok')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
        )
        assert proc.returncode == 0, proc.stderr
        assert "lazy-imports-ok" in proc.stdout

    @pytest.mark.anyio
    async def test_http_tool_exposed_when_enabled(self, monkeypatch, workspace):
        from config_loader.loader import ToolsConfig

        recorded = install_recording_stream(monkeypatch, [content_events("done")])
        session = make_session()
        await run_agent(
            session,
            "hi",
            make_config(enabled_tools=self.HTTP_CONFIG_TOOLS),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
            tools_config=ToolsConfig(http=True),
        )
        names = {t.name for t in (recorded["tools"] or [])}
        assert "http_request" in names
        assert not names.intersection(self.BROWSER_TOOLS)

    @pytest.mark.anyio
    async def test_browser_tools_exposed_when_enabled(self, monkeypatch, workspace):
        from config_loader.loader import ToolsConfig

        recorded = install_recording_stream(monkeypatch, [content_events("done")])
        session = make_session()
        await run_agent(
            session,
            "hi",
            make_config(enabled_tools=self.BROWSER_TOOLS),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
            tools_config=ToolsConfig(browser=True),
        )
        names = {t.name for t in (recorded["tools"] or [])}
        assert names.intersection(self.BROWSER_TOOLS)
        assert "http_request" not in names

    @pytest.mark.anyio
    async def test_http_blocked_destination_fails_closed(self, monkeypatch, workspace):
        from config_loader.loader import ToolsConfig
        import tools.http as http_mod

        def exploding_factory():
            raise AssertionError("client must not be created for blocked destinations")

        monkeypatch.setattr(http_mod, "_default_client", exploding_factory)
        install_fake_stream(
            monkeypatch,
            [
                tool_call_events("http_request", {"url": "http://127.0.0.1:8080/admin"}),
                content_events("blocked, moving on"),
            ],
        )
        session = make_session()
        result = await run_agent(
            session,
            "fetch admin panel",
            make_config(
                enabled_tools=self.HTTP_CONFIG_TOOLS, approval_mode="auto"
            ),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
            tools_config=ToolsConfig(http=True),
        )
        assert result.status == "completed"
        tool_msg = next(m for m in session.messages if m.role == "tool")
        assert tool_msg.metadata["ok"] is False
        assert "not a public address" in tool_msg.content

    @pytest.mark.anyio
    async def test_http_success_through_loop(self, monkeypatch, workspace):
        from config_loader.loader import ToolsConfig
        import tools.http as http_mod

        monkeypatch.setattr(
            http_mod, "_default_client", lambda: self._mock_http_client()
        )
        install_fake_stream(
            monkeypatch,
            [
                tool_call_events("http_request", {"url": "https://93.184.216.34/"}),
                content_events("fetched"),
            ],
        )
        session = make_session()
        result = await run_agent(
            session,
            "get the page",
            make_config(
                enabled_tools=self.HTTP_CONFIG_TOOLS, approval_mode="auto"
            ),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
            tools_config=ToolsConfig(http=True),
        )
        assert result.status == "completed"
        tool_msg = next(m for m in session.messages if m.role == "tool")
        assert tool_msg.metadata["ok"] is True
        assert "HTTP 200" in tool_msg.content
        assert "mock body" in tool_msg.content

    @pytest.mark.anyio
    async def test_http_request_requires_approval_in_ask_mode(self, monkeypatch, workspace):
        from config_loader.loader import ToolsConfig
        import tools.http as http_mod

        monkeypatch.setattr(
            http_mod, "_default_client", lambda: self._mock_http_client()
        )
        install_fake_stream(
            monkeypatch,
            [
                tool_call_events("http_request", {"url": "https://93.184.216.34/"}),
                content_events("done"),
            ],
        )
        session = make_session()
        captured = {}

        async def handler(request):
            captured["request"] = request
            return ApprovalResult(approved=True)

        set_approval_handler(handler)
        try:
            result = await run_agent(
                session,
                "get the page",
                make_config(enabled_tools=self.HTTP_CONFIG_TOOLS),  # ask mode
                lambda e: None,
                asyncio.Event(),
                workspace=workspace,
                tools_config=ToolsConfig(http=True),
            )
        finally:
            set_approval_handler(None)
        assert result.status == "completed"
        assert captured["request"].tool_name == "http_request"

    @pytest.mark.anyio
    async def test_browser_fails_closed_without_engine(self, monkeypatch, workspace):
        from config_loader.loader import ToolsConfig
        import tools.browser as browser_mod

        monkeypatch.setattr(browser_mod, "engine_available", lambda: False)
        install_fake_stream(
            monkeypatch,
            [
                tool_call_events("browser_open", {"url": "https://93.184.216.34/"}),
                content_events("no browser available"),
            ],
        )
        session = make_session()
        result = await run_agent(
            session,
            "open the page",
            make_config(enabled_tools=self.BROWSER_TOOLS, approval_mode="auto"),
            lambda e: None,
            asyncio.Event(),
            workspace=workspace,
            tools_config=ToolsConfig(browser=True),
        )
        assert result.status == "completed"
        tool_msg = next(m for m in session.messages if m.role == "tool")
        assert tool_msg.metadata["ok"] is False
        assert "engine" in tool_msg.content

    @pytest.mark.anyio
    async def test_turn_resources_released(self, workspace):
        """The shared HTTP client and browser worker are closed when the
        turn ends — nothing lingers between turns."""
        from agent.loop import _release_turn_resources
        from tools.protocol import ToolContext

        class FakeClient:
            def __init__(self):
                self.closed = False

            async def aclose(self):
                self.closed = True

        class FakeWorker:
            def __init__(self):
                self.closed = False

            async def close(self):
                self.closed = True

        client, worker = FakeClient(), FakeWorker()
        context = ToolContext(
            session_id="s", workspace=workspace, extra={"http_client": client, "browser_worker": worker}
        )
        resources = {"context": context}
        await _release_turn_resources(resources)
        assert client.closed
        assert worker.closed
        assert "http_client" not in context.extra
        assert "browser_worker" not in context.extra

        # No resources at all: no-op, no error.
        await _release_turn_resources({})
        await _release_turn_resources({"context": ToolContext(session_id="s", workspace=workspace)})


class TestStep7Memory:
    """Spec §6.14/§16 Phase 7: user-managed notes retrieve into the
    system prompt as bounded, untrusted context (gated by the [tools]
    memory toggle), retrieval failures degrade, and budget-aware
    compaction bounds the model context without touching the session."""

    @staticmethod
    def _memory_store(tmp_path):
        from memory.manager import MemoryStore
        from storage.database import initialize_database

        db = initialize_database(tmp_path / "data" / "mem.db")
        return MemoryStore(db), db

    @pytest.mark.anyio
    async def test_relevant_notes_join_as_delimited_user_message(self, monkeypatch, workspace, tmp_path):
        """Review #24: retrieved notes are a separate delimited user-role
        message — untrusted context, never system policy, never in system."""
        store, db = self._memory_store(tmp_path)
        try:
            store.save_note("Deploy checklist", "Always run migrations first.", tags=("ops",))
            recorded = install_recording_stream(monkeypatch, [content_events("done")])
            session = make_session()
            result = await run_agent(
                session,
                "how do I deploy?",
                make_config(),
                lambda e: None,
                asyncio.Event(),
                workspace=workspace,
                memory_store=store,
            )
            assert result.status == loop_mod.STATUS_COMPLETED
            messages = recorded["messages"]
            # The system prompt no longer carries notes.
            system = messages[0]
            assert system.role == "system"
            assert "Deploy checklist" not in system.content
            assert "Always run migrations first." not in system.content
            # Notes ride along as a delimited user-role message.
            notes_msgs = [m for m in messages if "<|user_notes|>" in m.content]
            assert len(notes_msgs) == 1
            notes = notes_msgs[0]
            assert notes.role == "user"
            assert "Deploy checklist" in notes.content
            assert "Always run migrations first." in notes.content
            assert "<|/user_notes|>" in notes.content
            # labelled untrusted, never policy / not the user's prompt
            assert "untrusted" in notes.content
        finally:
            db.close()

    @pytest.mark.anyio
    async def test_memory_toggle_off_skips_notes(self, monkeypatch, workspace, tmp_path):
        from config_loader.loader import ToolsConfig

        store, db = self._memory_store(tmp_path)
        try:
            store.save_note("Secret project", "SUP3RSECRET note token")
            recorded = install_recording_stream(monkeypatch, [content_events("done")])
            session = make_session()
            result = await run_agent(
                session,
                "what is the secret?",
                make_config(),
                lambda e: None,
                asyncio.Event(),
                workspace=workspace,
                tools_config=ToolsConfig(memory=False),
                memory_store=store,
            )
            assert result.status == loop_mod.STATUS_COMPLETED
            # No notes anywhere in the projection: not in the system prompt
            # and no delimited notes message at all.
            joined = "\n".join(m.content for m in recorded["messages"])
            assert "SUP3RSECRET note token" not in joined
            assert "<|user_notes|>" not in joined
        finally:
            db.close()

    @pytest.mark.anyio
    async def test_no_store_is_the_plain_path(self, monkeypatch, workspace):
        recorded = install_recording_stream(monkeypatch, [content_events("done")])
        session = make_session()
        result = await run_agent(
            session, "hi", make_config(), lambda e: None, asyncio.Event(), workspace=workspace
        )
        assert result.status == loop_mod.STATUS_COMPLETED
        assert "User note" not in recorded["messages"][0].content

    @pytest.mark.anyio
    async def test_retrieval_failure_degrades_to_no_notes(self, monkeypatch, workspace, tmp_path):
        store, db = self._memory_store(tmp_path)
        try:
            store.save_note("Note", "content")

            def boom(*args, **kwargs):
                raise RuntimeError("memory on fire")

            monkeypatch.setattr(store, "fts_search", boom)
            monkeypatch.setattr(store, "lexical_search", boom)
            recorded = install_recording_stream(monkeypatch, [content_events("done")])
            session = make_session()
            result = await run_agent(
                session,
                "content",
                make_config(),
                lambda e: None,
                asyncio.Event(),
                workspace=workspace,
                memory_store=store,
            )
            assert result.status == loop_mod.STATUS_COMPLETED
            assert "User note" not in recorded["messages"][0].content
        finally:
            db.close()

    @pytest.mark.anyio
    async def test_compaction_bounds_model_context(self, monkeypatch, workspace):
        from model.schemas import ChatMessage

        recorded = install_recording_stream(monkeypatch, [content_events("done")])
        session = make_session()
        # a long history: 12 large exchanges, far over a tiny budget
        for i in range(12):
            session.messages.append(
                ChatMessage.create("user", "q" * 4000 + str(i))
            )
            session.messages.append(
                ChatMessage.create("assistant", "a" * 4000 + str(i))
            )
        session.messages.append(ChatMessage.create("user", "final question"))
        before = len(session.messages)
        config = make_config(max_context_tokens=200)
        result = await run_agent(
            session, "final question", config, lambda e: None, asyncio.Event(), workspace=workspace
        )
        assert result.status == loop_mod.STATUS_COMPLETED
        # model context is bounded and records the compaction
        contents = [m.content for m in recorded["messages"]]
        assert any("compacted" in c for c in contents)
        assert len(recorded["messages"]) < before + 3
        # the canonical session is never truncated
        assert len(session.messages) == before + 1  # + the turn's assistant reply
        assert session.messages[-2].content == "final question"


class TestCloseOpenToolCalls:
    """Unit tests for the orphan-closing helper (review #9/#10)."""

    @staticmethod
    def _assistant_with_calls(*call_ids: str) -> ChatMessage:
        return ChatMessage.create(
            "assistant",
            "",
            metadata={
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                    for cid in call_ids
                ]
            },
        )

    def test_fills_missing_results(self):
        session = make_session()
        session.messages.append(self._assistant_with_calls("c1", "c2"))
        loop_mod._close_open_tool_calls(session, "max_tool_calls (1) reached")
        tool_msgs = [m for m in session.messages if m.role == "tool"]
        assert [m.tool_call_id for m in tool_msgs] == ["c1", "c2"]
        assert all(m.metadata["synthetic"] for m in tool_msgs)
        assert all(m.metadata["ok"] is False for m in tool_msgs)
        assert all("max_tool_calls" in m.content for m in tool_msgs)

    def test_noop_when_all_answered(self):
        session = make_session()
        session.messages.append(self._assistant_with_calls("c1"))
        session.messages.append(ChatMessage.create("tool", "r", tool_call_id="c1"))
        before = len(session.messages)
        loop_mod._close_open_tool_calls(session, "x")
        assert len(session.messages) == before

    def test_fills_only_missing(self):
        session = make_session()
        session.messages.append(self._assistant_with_calls("c1", "c2"))
        session.messages.append(ChatMessage.create("tool", "r1", tool_call_id="c1"))
        loop_mod._close_open_tool_calls(session, "x")
        synth = [m for m in session.messages if m.metadata.get("synthetic")]
        assert [m.tool_call_id for m in synth] == ["c2"]

    def test_noop_when_last_is_user(self):
        session = make_session()
        session.messages.append(ChatMessage.create("user", "hi"))
        before = len(session.messages)
        loop_mod._close_open_tool_calls(session, "x")
        assert len(session.messages) == before

    def test_noop_when_assistant_has_no_tool_calls(self):
        session = make_session()
        session.messages.append(ChatMessage.create("assistant", "final answer"))
        before = len(session.messages)
        loop_mod._close_open_tool_calls(session, "x")
        assert len(session.messages) == before
