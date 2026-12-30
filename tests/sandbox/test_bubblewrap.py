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

    def test_new_session_and_private_shm(self, workspace):
        profile = get_sandbox_profile("workspace")
        argv = build_bwrap_argv(
            profile, workspace, workspace, ["/usr/bin/true"], {"PATH": "/usr/bin"}
        )
        # Sandboxed commands must not control the host terminal...
        assert "--new-session" in argv
        # ...and /dev/shm is a private RAM-backed tmpfs, never the host's.
        assert argv[argv.index("--tmpfs") + 1] == "/dev/shm"

    def test_protect_git_binds_dangerous_paths_read_only(self, workspace):
        (workspace / ".git" / "hooks").mkdir(parents=True)
        (workspace / ".git" / "config").write_text("[core]\n")
        profile = get_sandbox_profile("workspace")
        argv = build_bwrap_argv(
            profile,
            workspace,
            workspace,
            ["/usr/bin/true"],
            {"PATH": "/usr/bin"},
            protect_git=True,
        )
        ro_pairs = {
            (argv[i + 1], argv[i + 2])
            for i, a in enumerate(argv)
            if a == "--ro-bind"
        }
        ws = workspace.resolve()
        for src, dst in (
            (str(ws / ".git" / "hooks"), f"{WORKSPACE_MOUNT_POINT}/.git/hooks"),
            (str(ws / ".git" / "config"), f"{WORKSPACE_MOUNT_POINT}/.git/config"),
        ):
            assert (src, dst) in ro_pairs
            # The ro bind must come AFTER the writable workspace bind so
            # it wins (later mounts overlay earlier ones in bwrap).
            positions = [
                i
                for i, a in enumerate(argv)
                if a == "--ro-bind" and (argv[i + 1], argv[i + 2]) == (src, dst)
            ]
            assert positions and min(positions) > argv.index("--bind")

    def test_protect_git_off_by_default(self, workspace):
        (workspace / ".git" / "hooks").mkdir(parents=True)
        profile = get_sandbox_profile("workspace")
        argv = build_bwrap_argv(
            profile, workspace, workspace, ["/usr/bin/true"], {"PATH": "/usr/bin"}
        )
        assert not any(a.endswith("/.git/hooks") for a in argv)

    def test_protect_git_skipped_for_non_writable_profiles(self, workspace):
        (workspace / ".git" / "hooks").mkdir(parents=True)
        profile = get_sandbox_profile("browser")
        argv = build_bwrap_argv(
            profile,
            workspace,
            workspace,
            ["/usr/bin/true"],
            {"PATH": "/usr/bin"},
            protect_git=True,
        )
        assert not any(".git/hooks" in a for a in argv)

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

    def test_all_profiles_declare_memory_limit_except_python_family(self):
        # H-06/§7: torch/CUDA reserve large virtual ranges at import time,
        # so the python-family profiles disable RLIMIT_AS.  Every other
        # profile keeps the RAM-first cap.
        for name in all_profile_names():
            profile = get_sandbox_profile(name)
            if name in ("workspace-python", "workspace-gpu"):
                assert profile.rlimit_as is None
            else:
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

    # -- H-06: /proc and selective /etc ------------------------------------

    def test_proc_is_mounted(self, workspace):
        profile = get_sandbox_profile("workspace")
        argv = build_bwrap_argv(
            profile, workspace, workspace, ["/usr/bin/true"], {"PATH": "/usr/bin"}
        )
        assert "--proc" in argv
        assert "/proc" in argv

    def test_etc_files_bound_read_only(self, workspace):
        # H-06: a few /etc files are bound read-only; /etc as a whole is
        # never bound.
        profile = get_sandbox_profile("workspace")
        argv = build_bwrap_argv(
            profile, workspace, workspace, ["/usr/bin/true"], {"PATH": "/usr/bin"}
        )
        pairs = list(zip(argv, argv[1:], argv[2:]))
        ro_triples = [(a, b, c) for a, b, c in pairs if a == "--ro-bind"]
        for src, _dest1, dest2 in ro_triples:
            assert not (src == "/etc" or src.startswith("/etc/")) or dest2 == src
        # When the host has them, the loader cache and passwd are present.
        if Path("/etc/ld.so.cache").exists():
            assert "/etc/ld.so.cache" in argv
        if Path("/etc/passwd").exists():
            assert "/etc/passwd" in argv
        # The whole /etc directory is never bound.
        assert ("--ro-bind", "/etc", "/etc") not in [
            (argv[i], argv[i + 1], argv[i + 2]) for i in range(len(argv) - 2)
        ]

    # -- §7 step 3: extra roots, fixed env, GPU devices ---------------------

    def test_ro_roots_bound_read_only_at_same_path(self, workspace, tmp_path):
        extra = tmp_path / "extra"
        extra.mkdir()
        profile = get_sandbox_profile("workspace")
        argv = build_bwrap_argv(
            profile,
            workspace,
            workspace,
            ["/usr/bin/true"],
            {"PATH": "/usr/bin"},
            ro_roots=[extra],
        )
        assert "--ro-bind-try" in argv
        i = argv.index("--ro-bind-try")
        assert argv[i + 1] == str(extra)
        assert argv[i + 2] == str(extra)

    def test_rw_roots_bound_read_write(self, workspace, tmp_path):
        extra = tmp_path / "writable"
        extra.mkdir()
        profile = get_sandbox_profile("workspace")
        argv = build_bwrap_argv(
            profile,
            workspace,
            workspace,
            ["/usr/bin/true"],
            {"PATH": "/usr/bin"},
            rw_roots=[extra],
        )
        assert "--bind-try" in argv
        i = argv.index("--bind-try")
        assert argv[i + 1] == str(extra)
        assert argv[i + 2] == str(extra)

    def test_relative_roots_rejected(self, workspace):
        profile = get_sandbox_profile("workspace")
        with pytest.raises(SandboxPathError):
            build_bwrap_argv(
                profile,
                workspace,
                workspace,
                ["/usr/bin/true"],
                {"PATH": "/usr/bin"},
                ro_roots=[Path("relative/root")],
            )

    def test_ro_roots_not_bound_for_non_workspace_profiles(self, workspace, tmp_path):
        # The browser profile has no workspace access; extra roots are not
        # bound for it either.
        extra = tmp_path / "extra"
        extra.mkdir()
        profile = get_sandbox_profile("browser")
        argv = build_bwrap_argv(
            profile,
            workspace,
            workspace,
            ["/usr/bin/true"],
            {"PATH": "/usr/bin"},
            ro_roots=[extra],
        )
        assert "--ro-bind-try" not in argv

    def test_path_roots_bound_read_only_and_prepended_to_path(self, workspace, tmp_path):
        # [sandbox].path_roots: visible read-only at the same absolute path
        # and prepended to the sandbox PATH (the installer wires the user
        # venv's bin/ through this).
        venv_bin = tmp_path / "venv" / "bin"
        venv_bin.mkdir(parents=True)
        profile = get_sandbox_profile("workspace-network")
        argv = build_bwrap_argv(
            profile,
            workspace,
            workspace,
            ["/usr/bin/true"],
            {"PATH": "/usr/bin:/bin"},
            path_roots=[venv_bin],
        )
        i = argv.index("--ro-bind-try")
        assert argv[i + 1] == str(venv_bin)
        assert argv[i + 2] == str(venv_bin)
        # The allowlisted host PATH is set first, then overridden by the
        # prepended value (last --setenv wins).
        path_values = [
            argv[k + 2]
            for k in range(len(argv) - 2)
            if argv[k] == "--setenv" and argv[k + 1] == "PATH"
        ]
        assert path_values[-1] == f"{venv_bin}:/usr/bin:/bin"

    def test_path_roots_relative_rejected(self, workspace):
        profile = get_sandbox_profile("workspace")
        with pytest.raises(SandboxPathError):
            build_bwrap_argv(
                profile,
                workspace,
                workspace,
                ["/usr/bin/true"],
                {"PATH": "/usr/bin"},
                path_roots=[Path("relative/bin")],
            )

    def test_path_roots_ignored_for_non_workspace_profiles(self, workspace, tmp_path):
        extra = tmp_path / "extra"
        extra.mkdir()
        profile = get_sandbox_profile("browser")
        argv = build_bwrap_argv(
            profile,
            workspace,
            workspace,
            ["/usr/bin/true"],
            {"PATH": "/usr/bin"},
            path_roots=[extra],
        )
        assert str(extra) not in argv
        # The allowlisted host PATH passes through unchanged (no prepend).
        path_values = [
            argv[k + 2]
            for k in range(len(argv) - 2)
            if argv[k] == "--setenv" and argv[k + 1] == "PATH"
        ]
        assert path_values == ["/usr/bin"]

    def test_ld_roots_bound_and_set_ld_library_path(self, workspace, tmp_path):
        # [sandbox].ld_roots: CUDA/oneAPI library directories are bound
        # read-only and set as the sandbox LD_LIBRARY_PATH.  The host
        # value is not allowlisted and must not pass through.
        cuda_lib = tmp_path / "opt" / "cuda" / "targets" / "x86_64-linux" / "lib"
        cuda_lib.mkdir(parents=True)
        profile = get_sandbox_profile("workspace-gpu")
        argv = build_bwrap_argv(
            profile,
            workspace,
            workspace,
            ["/usr/bin/true"],
            {"LD_LIBRARY_PATH": "/host/should/not/pass/through"},
            ld_roots=[cuda_lib],
        )
        assert "--ro-bind-try" in argv
        i = argv.index("--ro-bind-try")
        assert argv[i + 1] == str(cuda_lib)
        ld_values = [
            argv[k + 2]
            for k in range(len(argv) - 2)
            if argv[k] == "--setenv" and argv[k + 1] == "LD_LIBRARY_PATH"
        ]
        # Roots only — the host value is dropped.
        assert ld_values == [str(cuda_lib)]

    def test_ld_roots_without_host_value(self, workspace, tmp_path):
        lib = tmp_path / "lib"
        lib.mkdir()
        profile = get_sandbox_profile("workspace")
        argv = build_bwrap_argv(
            profile, workspace, workspace, ["/usr/bin/true"], {},
            ld_roots=[lib],
        )
        ld_values = [
            argv[k + 2]
            for k in range(len(argv) - 2)
            if argv[k] == "--setenv" and argv[k + 1] == "LD_LIBRARY_PATH"
        ]
        assert ld_values == [str(lib)]

    def test_fixed_env_applied_after_allowlist(self, workspace):
        profile = get_sandbox_profile("workspace-python")
        assert profile.fixed_env  # the python family declares fixed env
        argv = build_bwrap_argv(
            profile, workspace, workspace, ["/usr/bin/true"], {"PATH": "/usr/bin"}
        )
        # Cache locations point inside the sandbox-private /tmp ...
        for key in ("XDG_CACHE_HOME", "TORCH_HOME", "TRITON_CACHE_DIR"):
            i = argv.index("--setenv")
            # find this key specifically
            found = False
            for j, token in enumerate(argv):
                if token == "--setenv" and argv[j + 1] == key:
                    assert argv[j + 2].startswith("/tmp/")
                    found = True
            assert found, f"{key} not set"
        # ... and thread caps are present.
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            assert key in argv
        # fixed_env comes after the allowlist entries (order in argv).
        assert argv.index("--setenv", argv.index("--clearenv")) < argv.index(
            "--setenv", argv.index("XDG_CACHE_HOME") - 2
        )

    def test_gpu_devices_only_for_gpu_profile(self, workspace):
        base = get_sandbox_profile("workspace-python")
        argv = build_bwrap_argv(
            base, workspace, workspace, ["/usr/bin/true"], {"PATH": "/usr/bin"}
        )
        assert "--bind" in argv  # workspace bind
        # No nvidia device binds without the gpu profile.
        assert not any(t.startswith("/dev/nvidia") for t in argv)
        # No sysfs bind without the gpu profile.
        assert "--ro-bind" not in argv or "/sys" not in argv
        gpu = get_sandbox_profile("workspace-gpu")
        argv_gpu = build_bwrap_argv(
            gpu, workspace, workspace, ["/usr/bin/true"], {"PATH": "/usr/bin"}
        )
        # Existing host device nodes are bound read-write at the same path
        # with --dev-bind (a plain --bind would mark the mount nodev, and
        # opening a device node on a nodev mount fails with EACCES).
        for dev in sorted(Path("/dev").glob("nvidia*")):
            found = any(
                argv_gpu[j] == "--dev-bind" and argv_gpu[j + 1] == str(dev)
                for j in range(len(argv_gpu) - 1)
            )
            assert found, f"{dev} not bound with --dev-bind"
        if Path("/dev/dri").exists():
            assert "/dev/dri" in argv_gpu
        # sysfs is bound read-only for the gpu profile (the driver needs
        # /sys/bus/pci to enumerate GPUs; without it CUDA fails with
        # Error 304 even with the device nodes present).
        if Path("/sys").exists():
            found_sys = any(
                argv_gpu[j] == "--ro-bind" and argv_gpu[j + 1] == "/sys"
                for j in range(len(argv_gpu) - 1)
            )
            assert found_sys, "/sys not bound read-only for the gpu profile"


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

    @pytest.mark.anyio
    async def test_python_profile_runs_python_with_proc(self, workspace, bwrap_ready):
        # H-06/§7: the workspace-python profile must be able to run a real
        # interpreter (proc mount, /etc loader files, no RLIMIT_AS).
        profile = get_sandbox_profile("workspace-python")
        argv = build_bwrap_argv(
            profile,
            workspace,
            workspace,
            ["/usr/bin/bash", "-c", "python3 -c 'import os; print(os.getpid() > 0)'"],
            os.environ,
        )
        proc = await supervise_process(argv, timeout_seconds=30, output_limit_bytes=100000)
        assert proc.exit_code == 0, proc.stderr
        assert "True" in proc.stdout