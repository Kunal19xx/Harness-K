"""Bubblewrap sandbox profiles (spec §6.8, §9).

Named, immutable profiles.  The model can never select arbitrary mounts or
weaken a profile: :func:`get_sandbox_profile` fails closed on unknown names
and profiles only declare policy (network, writable roots, env allowlist,
limits).  The actual mount/namespace plumbing lives in
:mod:`sandbox.bubblewrap`, which turns a profile into a fixed argv.

Design note: host-specific runtime mounts (on Arch, ``/usr`` *and*
``/lib64``) are computed by ``build_bwrap_argv`` at call time, not stored
here, so a profile stays declarative and portable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Environment variables passed through to the sandbox by default.  ``HOME``
# is deliberately absent: it is always set to a sandbox-local value (never
# the host home).  Anything outside this allowlist is cleared by bwrap
# (``--clearenv``), so host secrets cannot leak in.
DEFAULT_ENV_ALLOWLIST: tuple[str, ...] = ("PATH", "LANG", "LC_ALL", "TERM")

# In-sandbox mount point for the active workspace.  Using a fixed, generic
# path keeps the host workspace path out of the sandbox.
WORKSPACE_MOUNT_POINT = "/workspace"

# Process/resource limit knobs a profile may declare.  ``None`` means the
# limit is not applied (documented as unavailable).
_LIMIT_SENTINEL = None

# Default cap on a sandboxed command's virtual address space (bytes), applied
# via ``prlimit --as`` (RAM-first: a runaway allocation must never be able to
# exhaust host RAM).  Generous enough for ordinary builds/scripts, low enough
# to bound a single misbehaving process.  ``None`` disables the cap.  Note:
# RLIMIT_AS bounds the whole address space, so programs that merely *reserve*
# large virtual memory (some JVMs/Go binaries) count against it; raise or clear
# this value in the profile if a legitimate workload trips it.
DEFAULT_RLIMIT_AS_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB


@dataclass(frozen=True, slots=True)
class SandboxProfile:
    """Immutable policy for one sandbox profile (spec §9).

    ``network`` controls whether a network namespace is isolated: ``False``
    adds ``--unshare-net`` (no host network).  ``workspace_writable``
    controls how the active workspace is bound.  The remaining fields are
    resource limits; ``max_output_bytes`` and ``timeout_seconds`` are
    enforced by process supervision, the ``rlimit_*`` fields by ``prlimit``.
    """

    name: str
    network: bool = False
    workspace_writable: bool = True
    env_allowlist: tuple[str, ...] = DEFAULT_ENV_ALLOWLIST
    max_output_bytes: int = 200_000
    timeout_seconds: float = 30.0
    rlimit_nproc: int | None = 1024
    rlimit_fsize: int | None = None
    rlimit_nofile: int | None = 4096
    rlimit_as: int | None = DEFAULT_RLIMIT_AS_BYTES
    description: str = ""
    # §7: fixed environment applied after the allowlist (declarative, never
    # model-controlled): pairs of (key, value) set via ``--setenv`` after the
    # host env was cleared.  Used for sandbox-local cache locations and
    # thread caps so a workload cannot write caches into the workspace or
    # saturate every core.
    fixed_env: tuple[tuple[str, str], ...] = ()
    # §7: may bind GPU device nodes (NVIDIA devices, /dev/dri) that exist
    # on the host.  Discovery happens in ``build_bwrap_argv`` at call time;
    # only the declarative permission lives here.
    gpu_devices: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("profile name must be non-empty")
        if not isinstance(self.env_allowlist, tuple):
            raise ValueError("env_allowlist must be a tuple")
        if not isinstance(self.fixed_env, tuple):
            raise ValueError("fixed_env must be a tuple of (key, value) pairs")
        for pair in self.fixed_env:
            if not isinstance(pair, tuple) or len(pair) != 2 or not all(
                isinstance(part, str) for part in pair
            ):
                raise ValueError("fixed_env entries must be (str, str) pairs")
        if self.max_output_bytes <= 0:
            raise ValueError("max_output_bytes must be positive")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.rlimit_as is not None and self.rlimit_as <= 0:
            raise ValueError("rlimit_as must be positive (or None to disable)")


def _workspace_profile() -> SandboxProfile:
    return SandboxProfile(
        name="workspace",
        network=False,
        workspace_writable=True,
        description=(
            "Default shell sandbox: no host network, writable active "
            "workspace only, minimal env allowlist."
        ),
    )


def _workspace_network_profile() -> SandboxProfile:
    return SandboxProfile(
        name="workspace-network",
        network=True,
        workspace_writable=True,
        description=(
            "Workspace sandbox with a host-visible network.  Enabled only by "
            "explicit configuration; a network namespace is not egress "
            "filtering."
        ),
    )


# §7: thread caps for the python-family profiles.  Without them a single
# torch command can saturate every core on the host; the cap keeps the
# sandboxed workload polite while still using multiple threads.
_PYTHON_THREAD_ENV: tuple[tuple[str, str], ...] = (
    ("OMP_NUM_THREADS", "8"),
    ("MKL_NUM_THREADS", "8"),
    ("OPENBLAS_NUM_THREADS", "8"),
    ("NUMEXPR_NUM_THREADS", "8"),
)

# §7: cache locations inside the sandbox's private /tmp.  HOME is
# workspace-bound, so without these a torch/triton/matplotlib import would
# write its caches into the workspace (or fail when the workspace is not
# writable).  Apps create the directories themselves when missing.
_PYTHON_CACHE_ENV: tuple[tuple[str, str], ...] = (
    ("XDG_CACHE_HOME", "/tmp/.cache"),
    ("TORCH_HOME", "/tmp/.cache/torch"),
    ("TRITON_CACHE_DIR", "/tmp/.cache/triton"),
    ("CUDA_CACHE_PATH", "/tmp/.cache/cuda"),
    ("MPLCONFIGDIR", "/tmp/.cache/matplotlib"),
    ("NUMBA_CACHE_DIR", "/tmp/.cache/numba"),
)


def _workspace_python_profile() -> SandboxProfile:
    return SandboxProfile(
        name="workspace-python",
        network=False,
        workspace_writable=True,
        # H-06/§7: torch/CUDA reserve large virtual address ranges at
        # import time; a 4 GiB RLIMIT_AS makes ``import torch`` fail before
        # any real work happens.  The cap is disabled for this profile;
        # the process/fd caps still bound fork bombs and fd leaks.
        rlimit_as=None,
        rlimit_nproc=4096,
        rlimit_nofile=4096,
        # §7: longer default wall-clock (the tool schema still caps at 300s).
        timeout_seconds=120.0,
        fixed_env=(*_PYTHON_CACHE_ENV, *_PYTHON_THREAD_ENV),
        description=(
            "Python workload sandbox: no host network, writable workspace, "
            "no address-space cap (torch/CUDA reserve large virtual ranges), "
            "higher process/fd caps, longer timeout, sandbox-local caches, "
            "and bounded thread counts."
        ),
    )


def _workspace_gpu_profile() -> SandboxProfile:
    return SandboxProfile(
        name="workspace-gpu",
        network=False,
        workspace_writable=True,
        rlimit_as=None,
        rlimit_nproc=4096,
        rlimit_nofile=4096,
        timeout_seconds=120.0,
        fixed_env=(*_PYTHON_CACHE_ENV, *_PYTHON_THREAD_ENV),
        # Device nodes (NVIDIA devices, /dev/dri) that exist on the host are
        # bound read-write by build_bwrap_argv at call time, and /sys is
        # bound read-only (the driver enumerates GPUs through sysfs).
        gpu_devices=True,
        description=(
            "GPU workload sandbox: like workspace-python plus read-write "
            "binds of the NVIDIA device nodes and /dev/dri that exist on "
            "the host, and a read-only /sys.  Off unless explicitly "
            "enabled by configuration."
        ),
    )


def _browser_profile() -> SandboxProfile:
    return SandboxProfile(
        name="browser",
        network=True,
        workspace_writable=False,
        max_output_bytes=200_000,
        description=(
            "Browser sandbox: network enabled, no workspace access by "
            "default, dedicated download quarantine."
        ),
    )


_PROFILES: dict[str, SandboxProfile] = {
    p.name: p
    for p in (
        _workspace_profile(),
        _workspace_network_profile(),
        _workspace_python_profile(),
        _workspace_gpu_profile(),
        _browser_profile(),
    )
}

VALID_PROFILE_NAMES: frozenset[str] = frozenset(_PROFILES)


def get_sandbox_profile(name: str) -> SandboxProfile:
    """Return a named immutable sandbox profile.

    Unknown profiles fail closed: a :class:`ValueError` is raised rather
    than returning a weakened default.  The model must never be able to
    invent or mutate a profile.
    """
    try:
        return _PROFILES[name]
    except KeyError:
        raise ValueError(
            f"unknown sandbox profile: {name!r} (valid: "
            f"{', '.join(sorted(VALID_PROFILE_NAMES))})"
        ) from None


def all_profile_names() -> tuple[str, ...]:
    return tuple(sorted(_PROFILES))


#: Profile reserved for the browser tool; never selectable for shell commands.
_BROWSER_PROFILE_NAME = "browser"


def model_selectable_profile_names() -> tuple[str, ...]:
    """Profile names the terminal tool lists in its tool schema (H-04).

    Every profile a shell command may run under appears in the enum —
    including network-capable ones — so the model can request a profile
    the harness allows via ``allowed_profiles``.  The runtime check in
    the terminal tool remains the real gate: a profile the harness does
    not allow is denied even when it appears in the enum.
    """
    return tuple(sorted(name for name in _PROFILES if name != _BROWSER_PROFILE_NAME))