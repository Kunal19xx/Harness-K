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

from sandbox.bubblewrap import ProcessResult, SandboxCheck
from tools.protocol import ToolContext
from tools.terminal import (
    RunCommandTool,
    _format_result,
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
        # H-04: the enum lists every model-selectable profile (including
        # network-capable ones the harness may allow); env is not exposed.
        assert "enum" in props["profile"]
        assert "workspace" in props["profile"]["enum"]
        assert "workspace-network" in props["profile"]["enum"]
        assert "browser" not in props["profile"]["enum"]
        assert "env" not in props

    def test_default_terminal_tools(self):
        tools = default_terminal_tools()
        assert [t.spec().name for t in tools] == ["run_command"]


class TestFormatResultBudget:
    def test_stderr_tail_survives_chatty_stdout(self):
        # M-05: a chatty stdout must not swallow the error text.  stderr
        # gets its own budget share and its tail (where tracebacks live)
        # is always visible.
        proc = ProcessResult(
            exit_code=1,
            stdout="O" * 50_000,
            stderr="E" * 50_000,
            elapsed_seconds=1.0,
        )
        result = _format_result("cmd", "/ws", "workspace", proc, max_chars=2000)
        content = result.content
        assert "--- stderr ---" in content
        stderr_section = content.split("--- stderr ---", 1)[1]
        assert "E" * 100 in stderr_section  # the tail survives
        assert "[... output truncated ...]" in content
        assert len(content) <= 2000

    def test_stdout_keeps_head_and_tail(self):
        # M-05: an over-budget stdout keeps head and tail with an explicit
        # omission marker between, instead of only the head.
        proc = ProcessResult(
            exit_code=0,
            stdout="H" * 1000 + "T" * 1000,
            stderr="",
            elapsed_seconds=0.1,
        )
        result = _format_result("cmd", "/ws", "workspace", proc, max_chars=2000)
        content = result.content
        assert "H" * 500 in content  # head kept
        assert "T" * 200 in content  # tail kept
        assert "[... output truncated ...]" in content
        assert len(content) <= 2000

    def test_small_streams_pass_through_untouched(self):
        proc = ProcessResult(exit_code=0, stdout="hello", stderr="warn", elapsed_seconds=0.1)
        result = _format_result("cmd", "/ws", "workspace", proc, max_chars=2000)
        assert "hello" in result.content
        assert "warn" in result.content
        assert "[... output truncated ...]" not in result.content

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
        # H-04: workspace-network may appear in the schema enum, but the
        # runtime allowed_profiles gate is the real guard: with the default
        # allowance ("workspace" only) execution must still be denied.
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


_UP_CHECK = SandboxCheck(
    bwrap_available=True, probe_ok=True, bwrap_path="/usr/bin/bwrap"
)


class TestProfileTimeoutAndRoots:
    """§7: profile-default timeouts and harness-provided sandbox roots.

    ``supervise_process`` is faked so the argv and the effective timeout
    can be inspected without spawning a sandbox.
    """

    @staticmethod
    def _install_fake(monkeypatch):
        import tools.terminal as terminal_mod

        calls: list[dict] = []

        async def fake_supervise(argv, timeout_seconds, output_limit_bytes,
                                 cancel_event=None, env=None):
            calls.append({"argv": list(argv), "timeout": timeout_seconds})
            return ProcessResult(exit_code=0, stdout="ok\n")

        monkeypatch.setattr(terminal_mod, "supervise_process", fake_supervise)
        return calls

    @pytest.mark.anyio
    async def test_timeout_default_comes_from_profile(self, workspace, monkeypatch):
        calls = self._install_fake(monkeypatch)
        ctx = _ctx(workspace, sandbox_check=_UP_CHECK)
        await RunCommandTool().execute(
            {"command": "true", "_call_id": "c1"}, ctx
        )
        assert calls[0]["timeout"] == 30.0  # workspace profile default

        calls2 = self._install_fake(monkeypatch)
        ctx2 = _ctx(
            workspace,
            sandbox_check=_UP_CHECK,
            allowed_profiles=("workspace-python",),
        )
        await RunCommandTool().execute(
            {"command": "true", "profile": "workspace-python", "_call_id": "c2"},
            ctx2,
        )
        assert calls2[0]["timeout"] == 120.0  # §7 python profile default

    @pytest.mark.anyio
    async def test_explicit_timeout_wins_over_profile_default(self, workspace, monkeypatch):
        calls = self._install_fake(monkeypatch)
        ctx = _ctx(workspace, sandbox_check=_UP_CHECK)
        await RunCommandTool().execute(
            {"command": "true", "timeout_seconds": 5, "_call_id": "c1"}, ctx
        )
        assert calls[0]["timeout"] == 5.0

    @pytest.mark.anyio
    async def test_default_profile_from_context_extra(self, workspace, monkeypatch):
        # M-07: [sandbox].default_profile reaches the tool via context.extra
        # (set by the loop from config) — the python profile's 120s default
        # timeout proves which profile was selected.
        calls = self._install_fake(monkeypatch)
        ctx = _ctx(
            workspace,
            sandbox_check=_UP_CHECK,
            allowed_profiles=("workspace-python",),
            sandbox_default_profile="workspace-python",
        )
        result = await RunCommandTool().execute(
            {"command": "true", "_call_id": "c1"}, ctx
        )
        assert result.ok
        assert calls[0]["timeout"] == 120.0

        # A made-up argument key cannot change the default; an explicit
        # "profile" argument still wins (subject to the allowlist gate).
        calls2 = self._install_fake(monkeypatch)
        result2 = await RunCommandTool().execute(
            {"command": "true", "default_profile": "workspace-gpu", "_call_id": "c2"},
            ctx,
        )
        assert result2.ok
        assert calls2[0]["timeout"] == 120.0

    @pytest.mark.anyio
    async def test_default_profile_outside_allowlist_denied(self, workspace, monkeypatch):
        # M-07: the allowlist remains the gate — a default profile that is
        # not allowed fails closed instead of silently falling back.
        self._install_fake(monkeypatch)
        ctx = _ctx(
            workspace,
            sandbox_check=_UP_CHECK,
            allowed_profiles=("workspace",),
            sandbox_default_profile="workspace-network",
        )
        result = await RunCommandTool().execute(
            {"command": "true", "_call_id": "c1"}, ctx
        )
        assert not result.ok
        assert result.error_code == "denied"

    @pytest.mark.anyio
    async def test_roots_from_context_extra_reach_argv(self, workspace, tmp_path, monkeypatch):
        calls = self._install_fake(monkeypatch)
        ro = tmp_path / "ro-root"
        rw = tmp_path / "rw-root"
        ro.mkdir()
        rw.mkdir()
        ctx = _ctx(
            workspace,
            sandbox_check=_UP_CHECK,
            sandbox_ro_roots=(ro,),
            sandbox_rw_roots=(rw,),
        )
        await RunCommandTool().execute(
            {"command": "true", "_call_id": "c1"}, ctx
        )
        argv = calls[0]["argv"]
        assert "--ro-bind-try" in argv
        i = argv.index("--ro-bind-try")
        assert argv[i + 1] == str(ro) and argv[i + 2] == str(ro)
        j = argv.index("--bind-try")
        assert argv[j + 1] == str(rw) and argv[j + 2] == str(rw)

    @pytest.mark.anyio
    async def test_path_roots_from_context_extra_reach_argv(self, workspace, tmp_path, monkeypatch):
        calls = self._install_fake(monkeypatch)
        venv_bin = tmp_path / "venv" / "bin"
        cuda_lib = tmp_path / "cuda" / "lib"
        venv_bin.mkdir(parents=True)
        cuda_lib.mkdir(parents=True)
        ctx = _ctx(
            workspace,
            sandbox_check=_UP_CHECK,
            sandbox_path_roots=(venv_bin,),
            sandbox_ld_roots=(cuda_lib,),
        )
        await RunCommandTool().execute(
            {"command": "true", "_call_id": "c1"}, ctx
        )
        argv = calls[0]["argv"]
        # Both roots are bound read-only at the same absolute path...
        ro_pairs = {
            (argv[k + 1], argv[k + 2])
            for k in range(len(argv) - 2)
            if argv[k] == "--ro-bind-try"
        }
        assert (str(venv_bin), str(venv_bin)) in ro_pairs
        assert (str(cuda_lib), str(cuda_lib)) in ro_pairs
        # ...and prepended to the corresponding environment variables.
        assert any(
            argv[k] == "--setenv"
            and argv[k + 1] == "PATH"
            and argv[k + 2].startswith(f"{venv_bin}:")
            for k in range(len(argv) - 2)
        )
        assert any(
            argv[k] == "--setenv"
            and argv[k + 1] == "LD_LIBRARY_PATH"
            and argv[k + 2] == str(cuda_lib)
            for k in range(len(argv) - 2)
        )

    @pytest.mark.anyio
    async def test_roots_cannot_be_injected_via_arguments(self, workspace, tmp_path, monkeypatch):
        # Model arguments have no ro/rw/path-root fields; anything smuggled in
        # via a made-up argument key must not reach the argv.
        calls = self._install_fake(monkeypatch)
        sneaky = tmp_path / "sneaky"
        sneaky.mkdir()
        ctx = _ctx(workspace, sandbox_check=_UP_CHECK)
        await RunCommandTool().execute(
            {"command": "true", "ro_roots": [str(sneaky)], "path_roots": [str(sneaky)], "ld_roots": [str(sneaky)], "_call_id": "c1"},
            ctx,
        )
        argv = calls[0]["argv"]
        assert "--ro-bind-try" not in argv
        assert str(sneaky) not in argv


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
