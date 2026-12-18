"""Terminal tool: sandboxed command execution (spec §6.7, step 3).

Command text is treated as untrusted.  It is executed through a fixed shell
entry point (``/usr/bin/bash -c``) *inside* the Bubblewrap sandbox; the
model-controlled string is passed as a single argv element and is never
concatenated into a host-side launcher command (there is no host shell at
all).  The working directory is validated against the authorized workspace.

If the sandbox is unavailable the tool fails closed — there is never a host
execution fallback.  ``[sandbox].enabled = false`` disables the tool the
same way (review #46); a disabled sandbox never means host execution.
Output is bounded and returned as untrusted tool output; the agent loop
delimits it in later model messages.

Interactive command sessions (spec §6.7 lists them as optional) were
removed as misleading stubs (review #43): the disabled-by-default
bookkeeping reported success without delivering input to any live shell.
Reimplement them on top of :func:`supervise_process` when the feature is
actually needed.
"""
from __future__ import annotations

import asyncio
import os
from typing import Mapping

from sandbox.bubblewrap import (
    SandboxPathError,
    build_bwrap_argv,
    supervise_process,
    validate_sandbox_environment,
    validate_workspace_path,
)
from sandbox.profiles import SandboxProfile, get_sandbox_profile
from tools.protocol import Tool, ToolContext, ToolResult, ToolSpec

# Fixed shell entry point inside the sandbox (never a host shell).
SHELL_ENTRYPOINT = "/usr/bin/bash"

# Hard ceiling on a single command string handed to the sandbox shell.
_MAX_COMMAND_CHARS = 8000
# Default ceiling on returned tool output characters (spec §8: 20,000).
_MAX_RESULT_CHARS = 20_000
# Profiles the model may request unless the harness allows more via
# ``context.extra["allowed_profiles"]``.  Network-capable profiles are not
# exposed until the network broker lands (step 6).
_DEFAULT_ALLOWED_PROFILES: tuple[str, ...] = ("workspace",)

# Cached capability check (avoids re-probing per command).  Reset in tests.
_sandbox_check_cache = None


def _sandbox_check() -> "object":
    global _sandbox_check_cache
    if _sandbox_check_cache is None:
        _sandbox_check_cache = validate_sandbox_environment()
    return _sandbox_check_cache


def reset_sandbox_check_cache() -> None:
    """Clear the cached capability check (used by tests)."""
    global _sandbox_check_cache
    _sandbox_check_cache = None


def _error(call_id: str, name: str, message: str, code: str = "tool_error") -> ToolResult:
    return ToolResult(tool_call_id=call_id, name=name, content=message, ok=False, error_code=code)


def _format_result(command: str, cwd: str, profile_name: str, proc, max_chars: int) -> ToolResult:
    """Build a bounded, clearly-delimited ToolResult from a ProcessResult."""
    name = "run_command"
    call_id = ""
    timed_out = proc.timed_out
    cancelled = proc.cancelled
    exit_code = proc.exit_code

    lines: list[str] = []
    if timed_out:
        lines.append(f"command TIMED OUT (killed); no exit code")
    elif cancelled:
        lines.append("command CANCELLED (killed); no exit code")
    else:
        lines.append(f"exit code: {exit_code}")
    lines.append(f"duration: {proc.elapsed_seconds:.2f}s")
    if proc.truncated:
        lines.append("output TRUNCATED at the configured limit")
    lines.append(f"cwd: {cwd}  profile: {profile_name}")

    stdout = proc.stdout
    stderr = proc.stderr
    if len(stdout) > max_chars:
        stdout = stdout[:max_chars]
    if len(stderr) > max_chars:
        stderr = stderr[:max_chars]
    lines.append("")
    lines.append("--- stdout ---")
    lines.append(stdout if stdout else "(no stdout)")
    lines.append("--- stderr ---")
    lines.append(stderr if stderr else "(no stderr)")

    content = "\n".join(lines)
    if len(content) > max_chars:
        content = content[:max_chars]

    # ``ok`` reflects whether the command could be executed at all.  A
    # non-zero exit code is a normal command outcome (data in the content),
    # not a tool failure; timeout/cancel are failures.
    ok = not timed_out and not cancelled
    error_code = None
    if timed_out:
        error_code = "timeout"
    elif cancelled:
        error_code = "cancelled"

    return ToolResult(
        tool_call_id=call_id,
        name=name,
        content=content,
        ok=ok,
        error_code=error_code,
        truncated=proc.truncated,
        metadata={
            "command": command,
            "cwd": cwd,
            "profile": profile_name,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "cancelled": cancelled,
            "duration_seconds": round(proc.elapsed_seconds, 3),
        },
    )


class RunCommandTool(Tool):
    """Run a shell command inside the Bubblewrap sandbox (spec §6.7)."""

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="run_command",
            description=(
                "Run a shell command inside an isolated Bubblewrap sandbox. "
                "The command has no host network access, sees only the active "
                "workspace (writable) and read-only system runtime, and a "
                "minimal environment. Paths outside the workspace and "
                "privilege escalation are blocked. Output is bounded. Never "
                "executes on the host."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": _MAX_COMMAND_CHARS,
                        "description": "Shell command to run inside the sandbox.",
                    },
                    "cwd": {
                        "type": "string",
                        "format": "path",
                        "default": ".",
                        "description": "Working directory, relative to the workspace.",
                    },
                    "timeout_seconds": {
                        "type": "number",
                        "minimum": 1,
                        "maximum": 300,
                        "default": 30,
                        "description": "Wall-clock limit before the command is killed.",
                    },
                    "profile": {
                        "type": "string",
                        "enum": list(_DEFAULT_ALLOWED_PROFILES),
                        "default": "workspace",
                        "description": "Sandbox profile.",
                    },
                },
                "required": ["command"],
            },
            risk="high",
            group="terminal",
            parallel_safe=False,
        )

    async def execute(self, arguments: Mapping[str, object], context: ToolContext) -> ToolResult:
        call_id = str(arguments.get("_call_id", ""))
        name = "run_command"
        command = str(arguments.get("command", "") or "")
        cwd_raw = str(arguments.get("cwd", ".") or ".")
        try:
            timeout = float(arguments.get("timeout_seconds", 30) or 30)
        except (TypeError, ValueError):
            timeout = 30.0
        profile_name = str(arguments.get("profile", "workspace") or "workspace")

        if not command.strip():
            return _error(call_id, name, "command is required", "invalid_arguments")

        # Cooperative cancellation before doing any work.
        if context.cancel_event is not None and context.cancel_event.is_set():
            return _error(call_id, name, "cancelled", "cancelled")

        # [sandbox].enabled is honored here (review #46): disabling the
        # sandbox disables the terminal tool.  It never means "run on host".
        if not context.extra.get("sandbox_enabled", True):
            return _error(
                call_id, name,
                "terminal tool disabled: [sandbox].enabled is false "
                "(commands never run outside the sandbox)",
                "denied",
            )

        # Validate cwd against the authorized workspace.
        try:
            cwd = validate_workspace_path(cwd_raw, context.workspace, must_exist=True)
        except (SandboxPathError, OSError) as exc:
            return _error(call_id, name, str(exc), "path_denied")
        if not cwd.is_dir():
            return _error(call_id, name, f"cwd is not a directory: {cwd_raw}", "invalid_path")

        # Validate the requested profile against what the harness allows.
        allowed = tuple(context.extra.get("allowed_profiles") or _DEFAULT_ALLOWED_PROFILES)
        if profile_name not in allowed:
            return _error(
                call_id, name,
                f"sandbox profile not allowed: {profile_name}", "denied",
            )
        try:
            profile = get_sandbox_profile(profile_name)
        except ValueError as exc:
            return _error(call_id, name, str(exc), "invalid_arguments")

        # Fail closed if the sandbox is unavailable — never run on host.
        check = context.extra.get("sandbox_check")
        if check is None:
            check = _sandbox_check()
        if not getattr(check, "ok", False):
            return _error(
                call_id, name,
                f"sandbox unavailable: {getattr(check, 'describe', lambda: 'unavailable')()}",
                "sandbox_unavailable",
            )

        # Build the sandbox argv.  The command string is a single argv element
        # for the fixed shell entry point; no host shell is involved.
        command_argv = [SHELL_ENTRYPOINT, "-c", command]
        try:
            argv = build_bwrap_argv(
                profile, context.workspace, cwd, command_argv, os.environ
            )
        except (SandboxPathError, OSError) as exc:
            return _error(call_id, name, f"sandbox setup failed: {exc}", "sandbox_error")

        # Supervise execution with bounded output, timeout, cancellation.
        bwrap_env = {"PATH": "/usr/bin:/bin"}
        try:
            proc = await supervise_process(
                argv,
                timeout_seconds=timeout,
                output_limit_bytes=profile.max_output_bytes,
                cancel_event=context.cancel_event,
                env=bwrap_env,
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — never leak stack traces to the model
            return _error(call_id, name, "sandboxed command failed to execute", "sandbox_error")

        max_chars = int(context.extra.get("max_output_chars") or _MAX_RESULT_CHARS)
        result = _format_result(command, cwd_raw, profile_name, proc, max_chars)
        result.tool_call_id = call_id
        return result


def default_terminal_tools() -> list[Tool]:
    """The terminal tool set exposed to the agent (step 3: run_command)."""
    return [RunCommandTool()]