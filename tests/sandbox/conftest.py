"""Shared fixtures for the sandbox test package.

The real-Bubblewrap tests are skipped when bwrap or the required kernel
namespaces are unavailable, so the suite stays green on hosts without
sandbox support (the terminal tool itself fails closed in that case).
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from sandbox.bubblewrap import validate_sandbox_environment

BWRAP_ON_PATH = shutil.which("bwrap") is not None


@pytest.fixture(scope="session")
def bwrap_ready() -> None:
    """Skip real-sandbox tests when bwrap or namespaces are unavailable."""
    if not BWRAP_ON_PATH:
        pytest.skip("bwrap not found on PATH")
    check = validate_sandbox_environment()
    if not check.ok:
        pytest.skip(f"sandbox capability probe failed: {check.describe()}")


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws