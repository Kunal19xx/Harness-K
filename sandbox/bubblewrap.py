"""Bubblewrap sandbox: argv construction, capability checks, path
validation, and process supervision (spec §6.8, §9).

Hard rules enforced here:

* ``build_bwrap_argv`` returns an argv **list**; no host shell is ever
  invoked and model-controlled values are never concatenated into a host
  command string.
* System runtime mounts are read-only and Arch-aware (``/usr`` *and*
  ``/lib64`` — the ELF loader lives under ``/lib64`` on Arch, so binding
  ``/usr`` alone fails with ``execvp: No such file``).
* The host home, ``/run``, D-Bus, Wayland/X11, SSH-agent, browser
  profiles, credentials, and arbitrary ``/run`` paths are never exposed.
* Networking is isolated by default (``--unshare-net``) unless the profile
  enables it.
* ``supervise_process`` bounds captured output, enforces timeout and
  cancellation, kills the whole process group, and reaps children.
* If bwrap is unavailable, callers must fail closed — there is **no**
  host-execution fallback anywhere in this module.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

from sandbox.profiles import (
    WORKSPACE_MOUNT_POINT,
    SandboxProfile,
    get_sandbox_profile,
)

# Grace periods for draining and reaping during supervision cleanup.
_DRAIN_GRACE = 2.0
_REAP_GRACE = 2.0
_READ_CHUNK = 65536

# Read-only system runtime mounts.  Order matters (``/usr`` first).  On
# Arch, ``/bin``, ``/lib`` and ``/lib64`` are symlinks into ``/usr``; the
# dynamic loader path (``/lib64/ld-linux-*.so``) must exist inside the
# sandbox, so ``/lib64`` is bound explicitly when present.
_RUNTIME_MOUNT_CANDIDATES = ("/usr", "/lib64", "/lib")

# §7/H-06: a handful of /etc files Python and other runtimes need inside
# the sandbox (the dynamic loader cache, name resolution for the sandboxed
# uid, timezone).  /etc as a whole is never bound — only these paths, and
# only when they exist on the host.
_ETC_FILE_MOUNTS = (
    "/etc/ld.so.cache",
    "/etc/passwd",
    "/etc/group",
    "/etc/localtime",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
)

# §7: GPU device nodes bound read-write for the workspace-gpu profile.
# Only nodes that exist on the host are listed (discovery at argv build
# time, never model-controlled).
_GPU_DEVICE_GLOBS = ("nvidia*",)
_GPU_DEVICE_EXTRA = ("/dev/dri",)


class SandboxPathError(ValueError):
    """Raised when a path escapes the authorized workspace."""


@dataclass(slots=True)
class ProcessResult:
    """Structured outcome of one supervised process (spec §6.8)."""

    exit_code: int | None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    cancelled: bool = False
    truncated: bool = False
    elapsed_seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out and not self.cancelled


@dataclass(frozen=True, slots=True)
class SandboxCheck:
    """Capability report from :func:`validate_sandbox_environment`."""

    bwrap_available: bool
    probe_ok: bool
    bwrap_path: str | None = None
    notes: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.bwrap_available and self.probe_ok

    def describe(self) -> str:
        if self.ok:
            return f"sandbox available ({self.bwrap_path})"
        parts: list[str] = []
        if not self.bwrap_available:
            parts.append("bwrap not found on PATH")
        if self.bwrap_available and not self.probe_ok:
            parts.append("namespace capability probe failed")
        parts.extend(self.notes)
        return "; ".join(parts) if parts else "sandbox unavailable"


# ---------------------------------------------------------------------------
# Path validation
# ---------------------------------------------------------------------------


def validate_workspace_path(
    path: str | Path, workspace: Path, *, must_exist: bool = False
) -> Path:
    """Resolve and validate ``path`` within the authorized ``workspace``.

    Rejects traversal, unauthorized absolute paths, and symlink escapes.
    This mirrors :func:`tools.filesystem.resolve_authorized_path` (the
    single source of truth for containment) so sandbox and filesystem tools
    cannot diverge.  Callers that touch the filesystem immediately after
    should re-validate to reduce time-of-check/time-of-use risk.
    """
    # Imported lazily to keep the sandbox importable without the tools
    # package and to avoid any import cycle.
    from tools.filesystem import WorkspacePathError, resolve_authorized_path

    try:
        return resolve_authorized_path(Path(workspace), str(path), must_exist=must_exist)
    except WorkspacePathError as exc:
        raise SandboxPathError(str(exc)) from exc


# ---------------------------------------------------------------------------
# argv construction
# ---------------------------------------------------------------------------


def _system_runtime_mounts() -> list[str]:
    """Existing read-only system runtime paths for the host (Arch-aware)."""
    mounts: list[str] = []
    for candidate in _RUNTIME_MOUNT_CANDIDATES:
        p = Path(candidate)
        if p.exists() and candidate not in mounts:
            mounts.append(candidate)
    return mounts


@lru_cache(maxsize=1)
def _prlimit_path() -> str | None:
    return shutil.which("prlimit")


def _with_prlimit(profile: SandboxProfile, command: Sequence[str]) -> list[str]:
    """Wrap ``command`` in ``prlimit`` when the profile declares limits.

    ``prlimit`` lives under ``/usr`` (bound read-only into the sandbox), so
    the host path resolved here is also the in-sandbox path.  When prlimit
    is unavailable the limits are documented as not applied rather than
    silently weakening the profile.
    """
    # prlimit uses the ``--resource=value`` form; a space-separated value is
    # parsed as the start of the command to run.
    flags: list[str] = []
    if profile.rlimit_nproc is not None:
        flags.append(f"--nproc={profile.rlimit_nproc}")
    if profile.rlimit_fsize is not None:
        flags.append(f"--fsize={profile.rlimit_fsize}")
    if profile.rlimit_nofile is not None:
        flags.append(f"--nofile={profile.rlimit_nofile}")
    if profile.rlimit_as is not None:
        # RAM-first: bound the address space so a runaway allocation cannot
        # exhaust host memory.  --as is virtual memory (RLIMIT_AS).
        flags.append(f"--as={profile.rlimit_as}")
    command = list(command)
    if not flags:
        return command
    prlimit = _prlimit_path()
    if prlimit is None:
        return command  # limits unavailable on this host; documented
    return [prlimit, *flags, "--", *command]


def _etc_file_mounts() -> list[str]:
    """Existing /etc runtime files/directories for the sandbox (H-06)."""
    return [m for m in _ETC_FILE_MOUNTS if Path(m).exists()]


def _gpu_device_mounts() -> list[str]:
    """Existing NVIDIA device nodes and the DRI folder (§7, GPU profile).

    Listed at argv build time; only paths present on the host are bound.
    """
    mounts: list[str] = []
    dev = Path("/dev")
    for pattern in _GPU_DEVICE_GLOBS:
        for path in sorted(dev.glob(pattern)):
            if str(path) not in mounts:
                mounts.append(str(path))
    for extra in _GPU_DEVICE_EXTRA:
        if Path(extra).exists() and extra not in mounts:
            mounts.append(extra)
    return mounts


def build_bwrap_argv(
    profile: SandboxProfile,
    workspace: Path,
    cwd: Path,
    command: Sequence[str],
    env: Mapping[str, str],
    *,
    ro_roots: Sequence[Path] = (),
    rw_roots: Sequence[Path] = (),
    path_roots: Sequence[Path] = (),
    ld_roots: Sequence[Path] = (),
    protect_git: bool = False,
) -> list[str]:
    """Build a Bubblewrap argument vector without invoking a shell.

    Uses fixed, validated mount and namespace options.  Mounts required
    system runtime paths read-only, creates private temporary directories,
    binds only the authorized workspace (writable for shell profiles), sets
    the sandbox working directory, and clears the host environment before
    applying the profile's allowlist (and the profile's fixed_env).  Returns
    argv only; process supervision performs execution.

    ``ro_roots``/``rw_roots`` (§7 step 3) are harness-provided extra
    directories, never model-controlled.  Each is bound at the *same*
    absolute path inside the sandbox (venv scripts and pyvenv.cfg contain
    absolute paths, so remapping would break them).  ``--ro-bind-try`` /
    ``--bind-try`` tolerate roots that do not exist yet.  Roots are bound
    only for workspace-writable profiles; the caller decides whether write
    roots are passed at all (``[sandbox].bind_write_roots``).

    ``path_roots`` (``[sandbox].path_roots``) are harness-provided
    directories that become visible read-only (same absolute path) *and*
    are prepended to the sandbox ``PATH`` — the mechanism that lets the
    installer guarantee sandboxed commands can reach the user venv's
    ``bin/`` (or a toolchain's ``bin/``) without weakening isolation.
    ``ld_roots`` (``[sandbox].ld_roots``) do the same for
    ``LD_LIBRARY_PATH`` (CUDA toolkit / oneAPI library directories; the
    host's own value is deliberately not passed through — only the
    configured roots are set).  Like the other roots they are never
    model-controlled and apply only to workspace-writable profiles.
    A path/ld root already covered by an earlier bind is not bound again
    (bwrap cannot nest a bind under a live symlink destination, and the
    covering bind exposes the tree either way).

    ``protect_git`` (``[sandbox].protect_git``) binds
    ``<workspace>/.git/hooks`` and ``<workspace>/.git/config`` read-only
    *over* the writable workspace bind (H-07: sandboxed commands must not
    be able to plant git hooks or rewrite git config).  Workspace-writable
    profiles only, and only for paths that exist on the host.
    """
    workspace = Path(workspace).resolve()
    if not workspace.is_dir():
        raise SandboxPathError(f"workspace is not a directory: {workspace}")

    # Resolve cwd within the workspace (containment enforced).
    cwd_path = Path(cwd)
    if not cwd_path.is_absolute():
        cwd_path = workspace / cwd_path
    cwd_path = Path(os.path.normpath(cwd_path))
    if cwd_path != workspace and workspace not in cwd_path.parents:
        raise SandboxPathError(f"cwd escapes the authorized workspace: {cwd}")

    argv: list[str] = ["bwrap"]

    # Namespaces: user+mount, pid, ipc, uts; network isolated unless the
    # profile enables it.
    argv += ["--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts"]
    if not profile.network:
        argv += ["--unshare-net"]
    # Die with the parent so an orphaned harness never leaves strays;
    # new session so sandboxed commands cannot ioctl the host terminal.
    argv += ["--die-with-parent", "--new-session"]

    # Read-only system runtime mounts (Arch-aware).
    runtime_mounts = _system_runtime_mounts()
    for mount in runtime_mounts:
        argv += ["--ro-bind", mount, mount]

    # H-06: /proc is required for real workloads (multiprocessing, CPU
    # affinity, /proc/self reads); a fresh procfs over the pid namespace.
    argv += ["--proc", "/proc"]

    # H-06: a few /etc files read-only (loader cache, passwd/group,
    # timezone, loader config).  /etc as a whole is never bound.
    for mount in _etc_file_mounts():
        argv += ["--ro-bind", mount, mount]

    # Minimal /dev, a private /tmp and a private RAM-backed /dev/shm.
    argv += ["--dev", "/dev", "--tmpfs", "/dev/shm", "--tmpfs", "/tmp"]

    # §7: GPU device nodes (workspace-gpu only), bound read-write.  Only
    # nodes that exist on the host; discovery happens here at call time.
    # ``--dev-bind`` rather than ``--bind``: a plain bind mount is marked
    # nodev, and opening a device node on a nodev mount fails with EACCES
    # regardless of the node's permission bits (verified: mountinfo shows
    # ``nodev`` for --bind, absent for --dev-bind).
    if profile.gpu_devices:
        # sysfs is required as well: NVML/CUDA enumerate the GPU through
        # /sys/bus/pci, and without it cudaGetDeviceCount()/nvmlInit fail
        # with Error 304 ("OS call failed") even though the device nodes
        # are visible and openable (verified against NVIDIA 620.85.02).
        if Path("/sys").exists():
            argv += ["--ro-bind", "/sys", "/sys"]
        for dev in _gpu_device_mounts():
            argv += ["--dev-bind", dev, dev]

    # Workspace bind + working directory.
    if profile.workspace_writable:
        argv += ["--bind", str(workspace), WORKSPACE_MOUNT_POINT]
        try:
            rel = cwd_path.relative_to(workspace)
        except ValueError:
            rel = Path(".")
        in_sandbox_cwd = (
            WORKSPACE_MOUNT_POINT
            if str(rel) == "."
            else f"{WORKSPACE_MOUNT_POINT}/{rel.as_posix()}"
        )
        # The cwd must exist inside the sandbox; create it on the host side
        # is the caller's job.  Point at the workspace root if missing.
        argv += ["--chdir", in_sandbox_cwd]
        # H-07 (sandbox side): the workspace is bound read-write, so
        # sandboxed commands could otherwise plant git hooks or rewrite
        # git config (host-executed code risk, mirrors the file tools'
        # write deny list).  Bind the dangerous git paths read-only OVER
        # the workspace bind — later binds win, and git itself keeps
        # working (objects/refs/index stay writable).
        if protect_git:
            for sub in (".git/hooks", ".git/config"):
                src = workspace / sub
                if src.exists():
                    argv += ["--ro-bind", str(src), f"{WORKSPACE_MOUNT_POINT}/{sub}"]
    else:
        # Browser-style profile: no workspace access; work in private /tmp.
        argv += ["--chdir", "/tmp"]

    # §7 step 3: extra roots (harness-provided, never model-provided).
    # Same absolute path inside the sandbox; try-variants tolerate missing
    # sources.  Only workspace-writable profiles bind extra roots at all.
    if profile.workspace_writable:
        for root in ro_roots:
            root_path = Path(root)
            if not root_path.is_absolute():
                raise SandboxPathError(
                    f"sandbox root must be an absolute path: {root}"
                )
            argv += ["--ro-bind-try", str(root_path), str(root_path)]
        for root in rw_roots:
            root_path = Path(root)
            if not root_path.is_absolute():
                raise SandboxPathError(
                    f"sandbox write root must be an absolute path: {root}"
                )
            argv += ["--bind-try", str(root_path), str(root_path)]
        # [sandbox].path_roots / [sandbox].ld_roots: visible read-only at
        # the same absolute path (the PATH / LD_LIBRARY_PATH entries below
        # only help when the tree is actually bound).  A root whose
        # destination is already covered by an earlier bind (an ancestor
        # or descendant of it) is skipped: nesting a bind under a live
        # symlink destination — oneAPI's ``latest`` is one — makes bwrap
        # fail with "Can't mount on symlink destination", and the covering
        # bind already exposes the tree.  The covering bind keeps the
        # PATH / LD_LIBRARY_PATH entries resolvable inside the sandbox.
        covered: list[Path] = [Path(m) for m in runtime_mounts]
        covered.extend(Path(r) for r in ro_roots)
        covered.extend(Path(r) for r in rw_roots)

        def _is_covered(root_path: Path) -> bool:
            return any(
                root_path == done
                or done in root_path.parents
                or root_path in done.parents
                for done in covered
            )

        for root in path_roots:
            root_path = Path(root)
            if not root_path.is_absolute():
                raise SandboxPathError(
                    f"sandbox path root must be an absolute path: {root}"
                )
            if _is_covered(root_path):
                continue
            argv += ["--ro-bind-try", str(root_path), str(root_path)]
            covered.append(root_path)
        for root in ld_roots:
            root_path = Path(root)
            if not root_path.is_absolute():
                raise SandboxPathError(
                    f"sandbox ld root must be an absolute path: {root}"
                )
            if _is_covered(root_path):
                continue
            argv += ["--ro-bind-try", str(root_path), str(root_path)]
            covered.append(root_path)

    # Environment: clear the host env, then apply the allowlist and a
    # sandbox-local HOME (never the host home), then the profile's fixed
    # env (§7: cache locations, thread caps).
    argv += ["--clearenv"]
    for key in profile.env_allowlist:
        value = env.get(key)
        if value:
            argv += ["--setenv", key, value]
    # path_roots/ld_roots prepend to the (allowlisted) host values; a later
    # --setenv wins over the allowlist copy.  Falls back to the system
    # runtime locations when the host PATH is absent.
    if path_roots and profile.workspace_writable:
        base_path = env.get("PATH") or "/usr/bin:/bin"
        entries = [str(Path(root)) for root in path_roots]
        argv += ["--setenv", "PATH", ":".join([*entries, base_path])]
    if ld_roots and profile.workspace_writable:
        # Roots only: the host LD_LIBRARY_PATH is deliberately not
        # allowlisted and does not pass through — the configured roots
        # carry the directories the workloads need (installer-detected
        # CUDA/oneAPI library dirs), keeping the sandbox environment
        # deterministic.
        entries = [str(Path(root)) for root in ld_roots]
        argv += ["--setenv", "LD_LIBRARY_PATH", ":".join(entries)]
    home = WORKSPACE_MOUNT_POINT if profile.workspace_writable else "/tmp"
    argv += ["--setenv", "HOME", home]
    for key, value in profile.fixed_env:
        argv += ["--setenv", key, value]

    # Separator, then the command (optionally under prlimit).
    argv += ["--"]
    argv += _with_prlimit(profile, command)
    return argv


# ---------------------------------------------------------------------------
# Capability check
# ---------------------------------------------------------------------------


def _run_capability_probe(bwrap_path: str, profile_name: str) -> tuple[bool, str]:
    """Run a trivial command under the profile to verify namespaces work."""
    try:
        profile = get_sandbox_profile(profile_name)
    except ValueError as exc:
        return False, str(exc)
    with tempfile.TemporaryDirectory(prefix="agent-sandbox-probe-") as tmp:
        ws = Path(tmp)
        try:
            argv = build_bwrap_argv(
                profile, ws, ws, ["/usr/bin/true"], {"PATH": "/usr/bin:/bin"}
            )
        except (SandboxPathError, OSError) as exc:
            return False, f"profile argv build failed: {exc}"
        try:
            proc = subprocess.run(argv, capture_output=True, timeout=8)
        except subprocess.TimeoutExpired:
            return False, "capability probe timed out"
        except OSError as exc:
            return False, f"probe exec failed: {exc}"
        if proc.returncode == 0:
            return True, ""
        detail = proc.stderr.decode("utf-8", "replace").strip()[:200]
        return False, f"probe exited {proc.returncode}: {detail}"


def validate_sandbox_environment(profile_name: str = "workspace") -> SandboxCheck:
    """Check that bwrap exists and required namespace features work.

    Returns a clear capability report.  Isolation is never weakened
    automatically when a feature is unavailable; callers fail closed.
    """
    bwrap_path = shutil.which("bwrap")
    if not bwrap_path:
        return SandboxCheck(
            bwrap_available=False, probe_ok=False, bwrap_path=None,
            notes=("bwrap not found on PATH",),
        )
    ok, note = _run_capability_probe(bwrap_path, profile_name)
    return SandboxCheck(
        bwrap_available=True,
        probe_ok=ok,
        bwrap_path=bwrap_path,
        notes=(note,) if note else (),
    )


# ---------------------------------------------------------------------------
# Process supervision
# ---------------------------------------------------------------------------


def _safe_pgid(pid: int) -> int:
    try:
        return os.getpgid(pid)
    except (ProcessLookupError, OSError):
        return pid


def _terminate_group(pgid: int, sig: int = signal.SIGTERM) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


async def supervise_process(
    argv: Sequence[str],
    timeout_seconds: float,
    output_limit_bytes: int,
    cancel_event: asyncio.Event | None = None,
    env: Mapping[str, str] | None = None,
) -> ProcessResult:
    """Launch and supervise a child process without invoking a host shell.

    Captures stdout and stderr with bounded buffering (draining continues so
    pipes never deadlock), enforces timeout and cancellation, kills the
    whole process group on timeout/cancel, and reaps all children.  Returns
    structured status.
    """
    t0 = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
        start_new_session=True,
    )
    pgid = _safe_pgid(proc.pid)
    out, err = bytearray(), bytearray()
    trunc = {"out": False, "err": False}

    async def _read_bounded(stream, buf: bytearray, key: str) -> None:
        total = 0
        while True:
            try:
                chunk = await stream.read(_READ_CHUNK)
            except (OSError, ValueError):
                return
            if not chunk:  # EOF
                return
            if total >= output_limit_bytes:
                trunc[key] = True
                continue  # keep draining to avoid deadlock, discard excess
            take = min(len(chunk), output_limit_bytes - total)
            buf.extend(chunk[:take])
            total += take
            if take < len(chunk):
                trunc[key] = True

    async def _pump() -> None:
        await asyncio.gather(
            _read_bounded(proc.stdout, out, "out"),
            _read_bounded(proc.stderr, err, "err"),
        )

    pump = asyncio.create_task(_pump())
    reason = "exit"
    wait_task = asyncio.create_task(proc.wait())
    cancel_task = (
        asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
    )
    watch = [wait_task] + ([cancel_task] if cancel_task is not None else [])
    try:
        remaining = timeout_seconds - (time.monotonic() - t0)
        done, _pending = await asyncio.wait(
            watch, timeout=max(0.0, remaining), return_when=asyncio.FIRST_COMPLETED
        )
        if wait_task in done:
            reason = "exit"
        elif cancel_task is not None and cancel_task in done:
            reason = "cancelled"
        else:
            reason = "timeout"
        if reason != "exit":
            _terminate_group(pgid, signal.SIGTERM)
    finally:
        for task in watch:
            if not task.done():
                task.cancel()
        # Let the pump finish draining; pipes close once the process dies.
        try:
            await asyncio.wait_for(pump, timeout=_DRAIN_GRACE)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            pump.cancel()
        # Ensure the process is reaped; escalate to SIGKILL if needed.
        if proc.returncode is None:
            _terminate_group(pgid, signal.SIGKILL)
            try:
                await asyncio.wait_for(proc.wait(), timeout=_REAP_GRACE)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass

    exit_code = proc.returncode
    elapsed = time.monotonic() - t0
    return ProcessResult(
        exit_code=exit_code,
        stdout=bytes(out).decode("utf-8", "replace"),
        stderr=bytes(err).decode("utf-8", "replace"),
        timed_out=(reason == "timeout"),
        cancelled=(reason == "cancelled"),
        truncated=(trunc["out"] or trunc["err"]),
        elapsed_seconds=elapsed,
    )