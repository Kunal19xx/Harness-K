"""Bubblewrap sandbox package (spec §6.8, §9).

Public surface:

* :mod:`sandbox.profiles` — :class:`SandboxProfile`, :func:`get_sandbox_profile`.
* :mod:`sandbox.bubblewrap` — :func:`build_bwrap_argv`,
  :func:`validate_sandbox_environment`, :func:`validate_workspace_path`,
  :func:`supervise_process`, :class:`ProcessResult`, :class:`SandboxCheck`.
"""
from __future__ import annotations

from sandbox.bubblewrap import (
    ProcessResult,
    SandboxCheck,
    SandboxPathError,
    build_bwrap_argv,
    supervise_process,
    validate_sandbox_environment,
    validate_workspace_path,
)
from sandbox.profiles import (
    DEFAULT_ENV_ALLOWLIST,
    VALID_PROFILE_NAMES,
    WORKSPACE_MOUNT_POINT,
    SandboxProfile,
    all_profile_names,
    get_sandbox_profile,
)

__all__ = [
    "DEFAULT_ENV_ALLOWLIST",
    "ProcessResult",
    "SandboxCheck",
    "SandboxPathError",
    "SandboxProfile",
    "VALID_PROFILE_NAMES",
    "WORKSPACE_MOUNT_POINT",
    "all_profile_names",
    "build_bwrap_argv",
    "get_sandbox_profile",
    "supervise_process",
    "validate_sandbox_environment",
    "validate_workspace_path",
]