"""Step 3 unit tests: the sandboxed terminal tool (spec §6.7).

Validation and fail-closed paths need no sandbox.  Real-execution tests
spawn Bubblewrap and are skipped when it is unavailable.  The central
guarantee tested here: when the sandbox is down the tool fails closed and
never runs anything on the host.
"""
from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import pytest

from sandbox.bubblewrap import SandboxCheck
from tools.protocol import ToolContext
from tools.terminal import (
    RunCommandTool,
    close_command_session,
    default_terminal_tools,
    reset_sandbox_check_cache,
    send_command_input,
    set_sessions_enabled,
    sessions_enabled,
    start_command_session,
)

BWRAP_ON_PATH = shutil.which("bwrap") is not None


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


@pytest.fixture(scope="session")
def real_sandbox_check() -> SandboxCheck:
    if not BWRAP_ON_PATH:
        pytest.skip("bwrap not found on PATH")
    from sandbox.bubblewrap import validate_sandbox_environment

    check = validate_sandbox_environment()
    if not check.ok:
        pytest.skip(f"sandbox capability probe failed: {check.describe()}")
    return check


def _ctx(
    workspace: Path,
    *,
    sandbox_check=None,
    cancel_event: asyncio.Event | None = None,
    **extra,
) -> ToolContext:
    ctx = ToolContext(session_id="t-test", workspace=workspace, cancel_event=cancel_event)
    if sandbox_check is not None:
        ctx.extra["sandbox_check"] = sandbox_check
    ctx.extra.update(extra)
    return ctx


_DOWN_CHECK = SandboxCheck(bwrap_available=False, probe_ok=False, notes=("test: down",))


class TestSpec:
    def test_tool_metadata(self):
        spec = RunCommandTool().spec()
        assert spec.name == "run_command"
        assert spec.risk == "high"
        assert spec.group == "terminal"
        assert spec.parallel_safe is False

    def test_schema_requires_command_and_restricts_profile(self):
        spec = RunCommandTool().spec()
        props = spec.parameters["properties"]
        assert "command" in spec.parameters["required"]
        assert "command" in props
        # The model can only pick an allowed profile; env is not exposed.
        assert "enum" in props["profile"]
        assert "env" not in props

    def test_default_terminal_tools(self):
        tools = default_terminal_tools()
        assert [t.spec().name for t in tools] == ["run_command"]

    def test_default_registry_includes_run_command(self):
        from agent.loop import default_registry

        registry = default_registry()
        assert registry.has("run_command")
        spec = registry.spec("run_command")
        assert spec is not None and spec.risk == "high"


class TestValidationFailClosed:
    @pytest.mark.anyio
    async def test_empty_command_rejected(self, workspace):
        result = await RunCommandTool().execute(
            {"command": "   ", "_call_id": "c1"}, _ctx(workspace)
        )
        assert not result.ok
        assert result.error_code == "invalid_arguments"

    @pytest.mark.anyio
    async def test_cwd_outside_workspace_rejected(self, workspace):
        result = await RunCommandTool().execute(
            {"command": "true", "cwd": "/etc", "_call_id": "c1"}, _ctx(workspace)
        )
        assert not result.ok
        assert result.error_code == "path_denied"

    @pytest.mark.anyio
    async def test_disallowed_profile_denied(self, workspace):
        # Network-capable profiles are not exposed to the model in this step.
        result = await RunCommandTool().execute(
            {"command": "true", "profile": "workspace-network", "_call_id": "c1"},
            _ctx(workspace),
        )
        assert not result.ok
        assert result.error_code == "denied"

    @pytest.mark.anyio
    async def test_sandbox_down_fails_closed_without_host_execution(self, workspace):
        # The command would create a file on the host if it ever ran there.
        canary = workspace.parent / "host_exec_canary.txt"
        if canary.exists():
            canary.unlink()
        result = await RunCommandTool().execute(
            {"command": f"touch {canary}", "_call_id": "c1"},
            _ctx(workspace, sandbox_check=_DOWN_CHECK),
        )
        assert not result.ok
        assert result.error_code == "sandbox_unavailable"
        # Nothing ran on the host: the canary was never created.
        assert not canary.exists()

    @pytest.mark.anyio
    async def test_cancelled_before_execution(self, workspace):
        cancel = asyncio.Event()
        cancel.set()
        result = await RunCommandTool().execute(
            {"command": "true", "_call_id": "c1"},
            _ctx(workspace, cancel_event=cancel),
        )
        assert not result.ok
        assert result.error_code == "cancelled"


@pytest.mark.skipif(not BWRAP_ON_PATH, reason="bwrap not found on PATH")
class TestRealExecution:
    @pytest.mark.anyio
    async def test_runs_command_and_captures_output(self, workspace, real_sandbox_check):
        result = await RunCommandTool().execute(
            {"command": "echo sandbox-ok && pwd", "_call_id": "c1"},
            _ctx(workspace, sandbox_check=real_sandbox_check),
        )
        assert result.ok
        assert "sandbox-ok" in result.content
        # The cwd inside the sandbox is the workspace mount point.
        assert "/workspace" in result.content
        assert result.metadata["exit_code"] == 0

    @pytest.mark.anyio
    async def test_workspace_write_visible_on_host(self, workspace, real_sandbox_check):
        result = await RunCommandTool().execute(
            {"command": "echo hello > note.txt", "_call_id": "c1"},
            _ctx(workspace, sandbox_check=real_sandbox_check),
        )
        assert result.ok
        assert (workspace / "note.txt").read_text() == "hello\n"

    @pytest.mark.anyio
    async def test_nonzero_exit_is_data_not_tool_failure(self, workspace, real_sandbox_check):
        result = await RunCommandTool().execute(
            {"command": "exit 3", "_call_id": "c1"},
            _ctx(workspace, sandbox_check=real_sandbox_check),
        )
        # The command ran; a non-zero exit is reported as data, ok stays True.
        assert result.ok
        assert result.metadata["exit_code"] == 3
        assert "exit code: 3" in result.content

    @pytest.mark.anyio
    async def test_timeout_is_a_tool_failure(self, workspace, real_sandbox_check):
        result = await RunCommandTool().execute(
            {"command": "sleep 30", "timeout_seconds": 1, "_call_id": "c1"},
            _ctx(workspace, sandbox_check=real_sandbox_check),
        )
        assert not result.ok
        assert result.error_code == "timeout"

    @pytest.mark.anyio
    async def test_output_is_bounded(self, workspace, real_sandbox_check):
        result = await RunCommandTool().execute(
            {"command": "yes abcdefghij | head -c 100000", "_call_id": "c1"},
            _ctx(workspace, sandbox_check=real_sandbox_check, max_output_chars=500),
        )
        assert len(result.content) <= 500 + 200  # bounded with header overhead


class TestCommandSessions:
    def test_disabled_by_default(self):
        assert sessions_enabled() is False

    @pytest.mark.anyio
    async def test_start_rejected_when_disabled(self, workspace):
        set_sessions_enabled(False)
        with pytest.raises(PermissionError):
            await start_command_session(context=_ctx(workspace))

    @pytest.mark.anyio
    async def test_session_lifecycle_when_enabled(self, workspace):
        set_sessions_enabled(True)
        try:
            session = await start_command_session(context=_ctx(workspace))
            assert session.session_id
            assert session.workspace == workspace
            # Bounded input is accepted for a live session.
            res = await send_command_input(session.session_id, "echo hi")
            assert res.ok
            # Closing an existing session returns True ...
            assert await close_command_session(session.session_id) is True
            # ... and a missing session returns False.
            assert await close_command_session(session.session_id) is False
        finally:
            set_sessions_enabled(False)

    @pytest.mark.anyio
    async def test_unknown_session_rejected(self):
        set_sessions_enabled(True)
        try:
            res = await send_command_input("no-such-session", "x")
            assert not res.ok
            assert res.error_code == "not_found"
        finally:
            set_sessions_enabled(False)