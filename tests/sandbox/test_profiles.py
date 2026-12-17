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

    def test_unknown_profile_fails_closed(self):
        with pytest.raises(ValueError):
            get_sandbox_profile("does-not-exist")

    def test_empty_profile_name_fails_closed(self):
        with pytest.raises(ValueError):
            get_sandbox_profile("")

    def test_valid_names_match_registry(self):
        assert VALID_PROFILE_NAMES == frozenset(all_profile_names())
        assert "workspace" in VALID_PROFILE_NAMES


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