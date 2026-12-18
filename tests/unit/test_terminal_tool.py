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
    default_terminal_tools,
    reset_sandbox_check_cache,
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




class TestSandboxConfigKnobs:
    """Review #46: [sandbox].enabled is honored by the terminal tool.

    Disabling the sandbox disables the tool — it never means host
    execution (the fail-closed guarantee is unchanged).
    """

    @pytest.mark.anyio
    async def test_disabled_sandbox_rejects_without_running(self, workspace):
        result = await RunCommandTool().execute(
            {"command": "echo hi", "_call_id": "c1"},
            _ctx(workspace, sandbox_enabled=False),
        )
        assert not result.ok
        assert result.error_code == "denied"
        assert "[sandbox].enabled" in result.content

    @pytest.mark.anyio
    async def test_enabled_sandbox_proceeds_to_validation(self, workspace):
        # With sandbox_enabled unset/true the tool proceeds past the knob
        # (it still fails closed later if the sandbox is unavailable).
        result = await RunCommandTool().execute(
            {"command": "echo hi", "_call_id": "c1"},
            _ctx(workspace),
        )
        assert result.error_code != "denied" or "[sandbox].enabled" not in result.content
