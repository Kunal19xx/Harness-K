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

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("profile name must be non-empty")
        if not isinstance(self.env_allowlist, tuple):
            raise ValueError("env_allowlist must be a tuple")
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