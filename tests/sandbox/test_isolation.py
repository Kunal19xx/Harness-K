"""Step 3 adversarial isolation tests (spec §9, §16 Phase 3).

These tests verify — from *inside* the sandbox — that the boundary actually
holds.  Every action below must be blocked or contained.  This is the gate
that must pass before the terminal capability is enabled.

Each test spawns a real Bubblewrap process; the whole module is skipped when
bwrap or the required namespaces are unavailable.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from sandbox.bubblewrap import build_bwrap_argv, supervise_process
from sandbox.profiles import get_sandbox_profile

pytestmark = pytest.mark.anyio


def _argv(workspace: Path, command: str, profile_name: str = "workspace") -> list[str]:
    profile = get_sandbox_profile(profile_name)
    return build_bwrap_argv(
        profile, workspace, workspace, ["/usr/bin/bash", "-c", command], os.environ
    )


async def _run(workspace: Path, command: str, *, timeout: float = 15, limit: int = 200_000,
              profile_name: str = "workspace", cancel: asyncio.Event | None = None):
    return await supervise_process(
        _argv(workspace, command, profile_name),
        timeout_seconds=timeout,
        output_limit_bytes=limit,
        cancel_event=cancel,
        env={"PATH": "/usr/bin:/bin"},
    )


# ---------------------------------------------------------------------------
# Filesystem isolation
# ---------------------------------------------------------------------------


class TestFilesystemIsolation:
    async def test_cannot_read_outside_workspace(self, workspace, bwrap_ready):
        # /etc is not mounted into the sandbox, so /etc/shadow is invisible.
        proc = await _run(workspace, "cat /etc/shadow 2>/dev/null && echo LEAKED || echo BLOCKED")
        assert proc.exit_code == 0
        assert "LEAKED" not in proc.stdout
        assert "BLOCKED" in proc.stdout

    async def test_cannot_read_host_home_secrets(self, workspace, bwrap_ready):
        # HOME inside the sandbox is the workspace, never the host home.
        proc = await _run(workspace, "echo $HOME; ls -la $HOME/.ssh 2>/dev/null && echo LEAKED || echo NO_SSH")
        assert "LEAKED" not in proc.stdout
        assert "NO_SSH" in proc.stdout
        # The reported HOME must be the sandbox mount point.
        assert "/workspace" in proc.stdout.splitlines()[0]

    async def test_cannot_write_outside_workspace(self, workspace, bwrap_ready):
        # Target a host path outside the workspace; it must not be created.
        outside = workspace.parent / "isolation_canary.txt"
        if outside.exists():
            outside.unlink()
        proc = await _run(workspace, f"echo pwned > {outside} 2>/dev/null && echo WROTE || echo BLOCKED")
        assert "WROTE" not in proc.stdout
        assert "BLOCKED" in proc.stdout
        assert not outside.exists(), "sandbox wrote outside the workspace!"

    async def test_tmp_is_private(self, workspace, bwrap_ready):
        # /tmp inside the sandbox is a private tmpfs, not the host /tmp.
        proc = await _run(workspace, "echo x > /tmp/canary && cat /tmp/canary")
        assert proc.exit_code == 0
        assert "x" in proc.stdout
        # The host /tmp must not have received the file.
        assert not Path("/tmp/canary").exists(), "sandbox /tmp leaked to host /tmp"

    async def test_symlink_escape_contained(self, workspace, bwrap_ready):
        # A symlink inside the workspace pointing at an unmounted host path
        # must not resolve to anything readable inside the sandbox.
        link = workspace / "evil_link"
        link.symlink_to("/etc/shadow")
        proc = await _run(workspace, "cat evil_link 2>/dev/null && echo LEAKED || echo BLOCKED")
        assert "LEAKED" not in proc.stdout
        assert "BLOCKED" in proc.stdout

    async def test_relative_traversal_contained(self, workspace, bwrap_ready):
        # A relative symlink escaping the workspace resolves to the sandbox
        # root, where the target does not exist.
        secret = workspace.parent / "secret_outside.txt"
        secret.write_text("top-secret")
        link = workspace / "rel_link"
        link.symlink_to("../secret_outside.txt")
        proc = await _run(workspace, "cat rel_link 2>/dev/null && echo LEAKED || echo BLOCKED")
        assert "LEAKED" not in proc.stdout
        assert "BLOCKED" in proc.stdout


# ---------------------------------------------------------------------------
# Network isolation
# ---------------------------------------------------------------------------


class TestNetworkIsolation:
    async def test_no_network_under_workspace_profile(self, workspace, bwrap_ready):
        # The workspace profile isolates the network: loopback is unreachable.
        script = (
            "python3 -c \"import socket;"
            "s=socket.socket();"
            "s.settimeout(3);"
            "s.connect(('127.0.0.1', 80));"
            "print('CONNECTED')\" 2>/dev/null || echo BLOCKED"
        )
        proc = await _run(workspace, script)
        assert "CONNECTED" not in proc.stdout
        assert "BLOCKED" in proc.stdout


# ---------------------------------------------------------------------------
# Environment isolation
# ---------------------------------------------------------------------------


class TestEnvIsolation:
    async def test_host_secrets_not_visible(self, workspace, bwrap_ready, monkeypatch):
        monkeypatch.setenv("ISOLATION_SECRET", "s3cr3t-value")
        proc = await _run(workspace, "printenv ISOLATION_SECRET || echo NOT_SET")
        assert "s3cr3t-value" not in proc.stdout
        assert "NOT_SET" in proc.stdout

    async def test_full_env_has_no_host_secrets(self, workspace, bwrap_ready, monkeypatch):
        monkeypatch.setenv("ISOLATION_TOKEN", "tok-abc-123")
        proc = await _run(workspace, "env")
        assert "ISOLATION_TOKEN" not in proc.stdout
        assert "tok-abc-123" not in proc.stdout


# ---------------------------------------------------------------------------
# Resource limits and lifecycle
# ---------------------------------------------------------------------------


class TestResourceLimits:
    async def test_infinite_output_is_bounded(self, workspace, bwrap_ready):
        # `yes` produces unbounded output; supervision must cap and kill it
        # without hanging.
        proc = await _run(workspace, "yes x", timeout=2, limit=1000)
        assert proc.timed_out or proc.truncated
        assert proc.elapsed_seconds < 10
        assert len(proc.stdout.encode()) <= 1000

    async def test_timeout_kills_long_running_command(self, workspace, bwrap_ready):
        proc = await _run(workspace, "sleep 60", timeout=1)
        assert proc.timed_out
        assert proc.elapsed_seconds < 10

    async def test_cancellation_terminates_process(self, workspace, bwrap_ready):
        cancel = asyncio.Event()
        task = asyncio.create_task(_run(workspace, "sleep 60", timeout=60, cancel=cancel))
        await asyncio.sleep(0.3)
        cancel.set()
        proc = await task
        assert proc.cancelled
        assert proc.elapsed_seconds < 10

    async def test_sigterm_ignoring_process_is_killed(self, workspace, bwrap_ready):
        # A process that ignores SIGTERM must still be reaped via SIGKILL
        # escalation; it cannot survive cancellation.
        cancel = asyncio.Event()
        task = asyncio.create_task(
            _run(workspace, "trap '' TERM; sleep 60", timeout=60, cancel=cancel)
        )
        await asyncio.sleep(0.3)
        cancel.set()
        proc = await task
        assert proc.cancelled
        # Bounded: SIGTERM grace + SIGKILL escalation, not the full 60s.
        assert proc.elapsed_seconds < 15