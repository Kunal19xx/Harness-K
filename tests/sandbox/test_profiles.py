"""Step 3 unit tests: sandbox profiles (spec §6.8, §9).

Profiles are immutable, declarative policy.  The model must never be able
to invent or mutate one, so unknown names fail closed.
"""
from __future__ import annotations

import dataclasses

import pytest

from sandbox.profiles import (
    DEFAULT_ENV_ALLOWLIST,
    VALID_PROFILE_NAMES,
    WORKSPACE_MOUNT_POINT,
    all_profile_names,
    get_sandbox_profile,
    model_selectable_profile_names,
)


class TestProfileLookup:
    def test_workspace_is_default_and_isolated(self):
        p = get_sandbox_profile("workspace")
        assert p.name == "workspace"
        assert p.network is False  # no host network
        assert p.workspace_writable is True
        assert p.timeout_seconds > 0
        assert p.max_output_bytes > 0

    def test_workspace_network_profile_has_network(self):
        p = get_sandbox_profile("workspace-network")
        assert p.network is True
        assert p.workspace_writable is True

    def test_browser_profile_has_no_workspace(self):
        p = get_sandbox_profile("browser")
        assert p.workspace_writable is False
        assert p.network is True

    def test_workspace_python_profile(self):
        # §7: torch/CUDA workloads need no RLIMIT_AS, higher nproc/fd caps,
        # a longer default timeout, and sandbox-local caches.
        p = get_sandbox_profile("workspace-python")
        assert p.network is False
        assert p.workspace_writable is True
        assert p.rlimit_as is None  # H-06: the 4 GiB cap breaks import torch
        assert p.rlimit_nproc is not None and p.rlimit_nproc >= 4096
        assert p.rlimit_nofile is not None and p.rlimit_nofile >= 4096
        assert p.timeout_seconds == 120.0
        assert p.gpu_devices is False
        keys = {k for k, _ in p.fixed_env}
        assert "XDG_CACHE_HOME" in keys
        assert "TORCH_HOME" in keys
        assert "TRITON_CACHE_DIR" in keys
        assert "OMP_NUM_THREADS" in keys
        assert "MKL_NUM_THREADS" in keys
        # Cache locations live inside the sandbox-private /tmp.
        for k, v in p.fixed_env:
            if k in ("XDG_CACHE_HOME", "TORCH_HOME", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"):
                assert v.startswith("/tmp/"), (k, v)

    def test_workspace_gpu_profile_is_python_plus_devices(self):
        # §7: workspace-gpu mirrors workspace-python and adds device binds.
        py = get_sandbox_profile("workspace-python")
        gpu = get_sandbox_profile("workspace-gpu")
        assert gpu.gpu_devices is True
        assert gpu.rlimit_as == py.rlimit_as is None
        assert gpu.timeout_seconds == py.timeout_seconds
        assert dict(gpu.fixed_env) == dict(py.fixed_env)

    def test_fixed_env_rejects_bad_construction(self):
        from sandbox.profiles import SandboxProfile

        with pytest.raises(ValueError):
            SandboxProfile(name="bad-env", fixed_env="X=1")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            SandboxProfile(name="bad-env", fixed_env=(("A",),))  # type: ignore[arg-type]

    def test_unknown_profile_fails_closed(self):
        with pytest.raises(ValueError):
            get_sandbox_profile("does-not-exist")

    def test_empty_profile_name_fails_closed(self):
        with pytest.raises(ValueError):
            get_sandbox_profile("")

    def test_valid_names_match_registry(self):
        assert VALID_PROFILE_NAMES == frozenset(all_profile_names())
        assert "workspace" in VALID_PROFILE_NAMES

    def test_model_selectable_names_exclude_browser(self):
        # H-04: the terminal tool schema lists every shell-selectable
        # profile (including network-capable ones); the browser profile is
        # reserved for the browser tool and must not appear.
        names = model_selectable_profile_names()
        assert "workspace" in names
        assert "workspace-network" in names
        # §7: the python-family profiles are model-selectable in the schema;
        # the runtime allowlist ([sandbox].python_profile) is the real gate.
        assert "workspace-python" in names
        assert "workspace-gpu" in names
        assert "browser" not in names
        assert set(names) <= VALID_PROFILE_NAMES


class TestProfileSafety:
    def test_home_not_in_default_allowlist(self):
        # HOME is always sandbox-local; it must never be inherited from host.
        assert "HOME" not in DEFAULT_ENV_ALLOWLIST

    def test_allowlist_is_minimal(self):
        # Only the documented minimal set is allowed by default.
        assert set(DEFAULT_ENV_ALLOWLIST) <= {"PATH", "LANG", "LC_ALL", "TERM"}

    def test_profile_is_immutable(self):
        p = get_sandbox_profile("workspace")
        with pytest.raises(dataclasses.FrozenInstanceError):
            p.network = True  # type: ignore[misc]

    def test_profile_rejects_bad_construction(self):
        from sandbox.profiles import SandboxProfile

        with pytest.raises(ValueError):
            SandboxProfile(name="")
        with pytest.raises(ValueError):
            SandboxProfile(name="x", max_output_bytes=0)
        with pytest.raises(ValueError):
            SandboxProfile(name="x", timeout_seconds=0)

    def test_workspace_mount_point_is_generic(self):
        # The in-sandbox path must not leak the host workspace path.
        assert WORKSPACE_MOUNT_POINT == "/workspace"