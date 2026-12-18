"""Step 3 tests: Bubblewrap argv construction, path validation, and process
supervision (spec §6.8, §9).

The argv tests are pure (no process is spawned).  The supervision/capability
tests spawn real Bubblewrap processes and are skipped when bwrap or the
required namespaces are unavailable.
"""
from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path

import pytest

from sandbox.bubblewrap import (
    ProcessResult,
    SandboxPathError,
    build_bwrap_argv,
    supervise_process,
    validate_sandbox_environment,
    validate_workspace_path,
)
from sandbox.profiles import (
    DEFAULT_RLIMIT_AS_BYTES,
    WORKSPACE_MOUNT_POINT,
    SandboxProfile,
    all_profile_names,
    get_sandbox_profile,
)

BWRAP_ON_PATH = shutil.which("bwrap") is not None


# ---------------------------------------------------------------------------
# argv construction (pure — no process spawned)
# ---------------------------------------------------------------------------


class TestBuildBwrapArgv:
    def test_returns_argv_list_starting_with_bwrap(self, workspace):
        profile = get_sandbox_profile("workspace")
        argv = build_bwrap_argv(
            profile, workspace, workspace, ["/usr/bin/true"], {"PATH": "/usr/bin"}
        )
        assert isinstance(argv, list)
        assert all(isinstance(x, str) for x in argv)
        assert argv[0] == "bwrap"

    def test_isolates_namespaces(self, workspace):
        profile = get_sandbox_profile("workspace")
        argv = build_bwrap_argv(
            profile, workspace, workspace, ["/usr/bin/true"], {"PATH": "/usr/bin"}
        )
        for flag in ("--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts"):
            assert flag in argv
        # Default workspace profile must isolate the network.
        assert "--unshare-net" in argv
        assert "--die-with-parent" in argv

    def test_network_profile_omits_unshare_net(self, workspace):
        profile = get_sandbox_profile("workspace-network")
        argv = build_bwrap_argv(
            profile, workspace, workspace, ["/usr/bin/true"], {"PATH": "/usr/bin"}
        )
        assert "--unshare-net" not in argv

    def test_runtime_mounts_are_read_only(self, workspace):
        profile = get_sandbox_profile("workspace")
        argv = build_bwrap_argv(
            profile, workspace, workspace, ["/usr/bin/true"], {"PATH": "/usr/bin"}
        )
        # /usr is bound read-only; the pair (--ro-bind <src> <dest>) is intact.
        i = argv.index("--ro-bind")
        assert argv[i + 1] == "/usr"
        assert argv[i + 2] == "/usr"
        # Arch needs /lib64 for the ELF loader; assert it is bound when present.
        if Path("/lib64").exists():
            assert "/lib64" in argv

    def test_private_dev_and_tmp(self, workspace):
        profile = get_sandbox_profile("workspace")
        argv = build_bwrap_argv(
            profile, workspace, workspace, ["/usr/bin/true"], {"PATH": "/usr/bin"}
        )
        assert "--dev" in argv and "/dev" in argv
        assert "--tmpfs" in argv and "/tmp" in argv

    def test_workspace_bound_writable_and_chdir(self, workspace):
        profile = get_sandbox_profile("workspace")
        argv = build_bwrap_argv(
            profile, workspace, workspace, ["/usr/bin/true"], {"PATH": "/usr/bin"}
        )
        i = argv.index("--bind")
        assert argv[i + 1] == str(workspace.resolve())
        assert argv[i + 2] == WORKSPACE_MOUNT_POINT
        assert "--chdir" in argv

    def test_browser_profile_has_no_workspace(self, workspace):
        profile = get_sandbox_profile("browser")
        argv = build_bwrap_argv(
            profile, workspace, workspace, ["/usr/bin/true"], {"PATH": "/usr/bin"}
        )
        assert "--bind" not in argv
        # Works in private /tmp, HOME is sandbox-local (not host home).
        assert "/tmp" in argv
        home_i = argv.index("--setenv")
        # find the HOME setenv specifically
        for j, token in enumerate(argv):
            if token == "--setenv" and argv[j + 1] == "HOME":
                assert argv[j + 2] != str(Path.home())
                break
        else:  # pragma: no cover
            pytest.fail("HOME not set in argv")

    def test_env_is_cleared_and_home_is_sandbox_local(self, workspace, monkeypatch):
        monkeypatch.setenv("HOME", "/host/secret/home")
        monkeypatch.setenv("TOP_SECRET", "leak-me")
        profile = get_sandbox_profile("workspace")
        argv = build_bwrap_argv(
            profile,
            workspace,
            workspace,
            ["/usr/bin/true"],
            {"PATH": "/usr/bin", "HOME": "/host/secret/home", "TOP_SECRET": "leak-me"},
        )
        assert "--clearenv" in argv
        # The host home value must never appear in argv.
        assert "/host/secret/home" not in argv
        # A non-allowlisted secret must never be passed through.
        assert "TOP_SECRET" not in argv
        assert "leak-me" not in argv
        # HOME is set to the sandbox mount point, not the host home.
        for j, token in enumerate(argv):
            if token == "--setenv" and argv[j + 1] == "HOME":
                assert argv[j + 2] == WORKSPACE_MOUNT_POINT
                break
        else:  # pragma: no cover
            pytest.fail("HOME not set in argv")

    def test_command_is_a_single_argv_element_after_separator(self, workspace):
        profile = get_sandbox_profile("workspace")
        # A command with shell metacharacters must stay one argv element and
        # never be interpreted by a host shell.
        dangerous = "echo hi; rm -rf / | bash"
        argv = build_bwrap_argv(
            profile,
            workspace,
            workspace,
            ["/usr/bin/bash", "-c", dangerous],
            {"PATH": "/usr/bin"},
        )
        sep = argv.index("--")
        command_part = argv[sep + 1 :]
        # The dangerous string is present exactly once as a single element.
        assert command_part.count(dangerous) == 1
        assert dangerous in command_part
        # No host shell wrapper (sh -c) is introduced around it.
        assert "sh" not in command_part

    def test_cwd_escaping_workspace_rejected(self, workspace):
        profile = get_sandbox_profile("workspace")
        with pytest.raises(SandboxPathError):
            build_bwrap_argv(
                profile, workspace, Path("/etc"), ["/usr/bin/true"], {"PATH": "/usr/bin"}
            )

    def test_relative_cwd_inside_workspace_ok(self, workspace):
        sub = workspace / "sub"
        sub.mkdir()
        profile = get_sandbox_profile("workspace")
        argv = build_bwrap_argv(
            profile, workspace, sub, ["/usr/bin/true"], {"PATH": "/usr/bin"}
        )
        assert "--chdir" in argv
        i = argv.index("--chdir")
        assert WORKSPACE_MOUNT_POINT in argv[i + 1]

    def test_non_directory_workspace_rejected(self, tmp_path):
        profile = get_sandbox_profile("workspace")
        with pytest.raises(SandboxPathError):
            build_bwrap_argv(
                profile, tmp_path / "missing", tmp_path, ["/usr/bin/true"], {}
            )

    # -- RAM-first memory limit (#18) -------------------------------------

    def test_workspace_profile_declares_memory_limit(self):
        # RAM-first: the default profile bounds virtual address space so a
        # runaway allocation cannot exhaust host RAM.
        profile = get_sandbox_profile("workspace")
        assert profile.rlimit_as == DEFAULT_RLIMIT_AS_BYTES
        assert profile.rlimit_as > 0

    def test_all_profiles_declare_memory_limit(self):
        for name in all_profile_names():
            profile = get_sandbox_profile(name)
            assert profile.rlimit_as is not None and profile.rlimit_as > 0

    def test_memory_limit_is_passed_to_prlimit(self, workspace):
        profile = get_sandbox_profile("workspace")
        argv = build_bwrap_argv(
            profile, workspace, workspace, ["/usr/bin/true"], {"PATH": "/usr/bin"}
        )
        if shutil.which("prlimit") is None:
            pytest.skip("prlimit not on PATH; rlimits documented as not applied")
        sep = argv.index("--")
        command_part = argv[sep + 1 :]
        # prlimit wraps the command and carries the --as virtual-memory cap.
        assert command_part[0].endswith("prlimit")
        assert f"--as={DEFAULT_RLIMIT_AS_BYTES}" in command_part

    def test_memory_limit_disabled_when_none(self, workspace):
        profile = SandboxProfile(name="nomem-test", rlimit_as=None)
        argv = build_bwrap_argv(
            profile, workspace, workspace, ["/usr/bin/true"], {"PATH": "/usr/bin"}
        )
        assert not any(t.startswith("--as=") for t in argv)

    def test_nonpositive_memory_limit_rejected(self):
        with pytest.raises(ValueError):
            SandboxProfile(name="bad-mem", rlimit_as=0)


# ---------------------------------------------------------------------------
# path validation
# ---------------------------------------------------------------------------


class TestValidateWorkspacePath:
    def test_resolves_inside_workspace(self, workspace):
        (workspace / "a.txt").write_text("x")
        p = validate_workspace_path("a.txt", workspace, must_exist=True)
        assert p == (workspace / "a.txt").resolve()

    def test_rejects_traversal(self, workspace):
        with pytest.raises(SandboxPathError):
            validate_workspace_path("../outside.txt", workspace)

    def test_rejects_absolute_outside(self, workspace):
        with pytest.raises(SandboxPathError):
            validate_workspace_path("/etc/passwd", workspace)

    def test_must_exist(self, workspace):
        with pytest.raises(SandboxPathError):
            validate_workspace_path("nope.txt", workspace, must_exist=True)


# ---------------------------------------------------------------------------
# process supervision (real bwrap)
# ---------------------------------------------------------------------------


def _sandbox_argv(workspace: Path, command: str, profile_name: str = "workspace"):
    profile = get_sandbox_profile(profile_name)
    return build_bwrap_argv(
        profile, workspace, workspace, ["/usr/bin/bash", "-c", command], os.environ
    )


@pytest.mark.skipif(not BWRAP_ON_PATH, reason="bwrap not found on PATH")
class TestSuperviseProcess:
    @pytest.mark.anyio
    async def test_runs_true(self, workspace, bwrap_ready):
        argv = _sandbox_argv(workspace, "true")
        proc = await supervise_process(argv, timeout_seconds=10, output_limit_bytes=100000)
        assert isinstance(proc, ProcessResult)
        assert proc.exit_code == 0
        assert not proc.timed_out and not proc.cancelled

    @pytest.mark.anyio
    async def test_captures_stdout(self, workspace, bwrap_ready):
        argv = _sandbox_argv(workspace, "echo hello-sandbox")
        proc = await supervise_process(argv, timeout_seconds=10, output_limit_bytes=100000)
        assert proc.exit_code == 0
        assert "hello-sandbox" in proc.stdout

    @pytest.mark.anyio
    async def test_workspace_write_lands_on_host(self, workspace, bwrap_ready):
        argv = _sandbox_argv(workspace, "echo data > inside.txt && cat inside.txt")
        proc = await supervise_process(argv, timeout_seconds=10, output_limit_bytes=100000)
        assert proc.exit_code == 0
        assert "data" in proc.stdout
        assert (workspace / "inside.txt").read_text() == "data\n"

    @pytest.mark.anyio
    async def test_timeout_kills_process(self, workspace, bwrap_ready):
        argv = _sandbox_argv(workspace, "sleep 30")
        proc = await supervise_process(argv, timeout_seconds=1, output_limit_bytes=100000)
        assert proc.timed_out
        assert proc.elapsed_seconds < 10  # killed promptly, not after 30s

    @pytest.mark.anyio
    async def test_output_limit_truncates(self, workspace, bwrap_ready):
        argv = _sandbox_argv(workspace, "yes abcdefghij | head -c 100000")
        proc = await supervise_process(argv, timeout_seconds=10, output_limit_bytes=500)
        assert proc.truncated
        assert len(proc.stdout.encode()) <= 500

    @pytest.mark.anyio
    async def test_cancellation_kills_process(self, workspace, bwrap_ready):
        argv = _sandbox_argv(workspace, "sleep 30")
        cancel = asyncio.Event()
        task = asyncio.create_task(
            supervise_process(
                argv, timeout_seconds=30, output_limit_bytes=100000, cancel_event=cancel
            )
        )
        await asyncio.sleep(0.3)
        cancel.set()
        proc = await task
        assert proc.cancelled
        assert proc.elapsed_seconds < 10