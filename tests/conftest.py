"""Shared pytest configuration for the whole test suite.

Review (test gaps): anyio's default ``anyio_backend`` fixture parameterizes
over *every* installed backend, so the suite would also run on trio — and
fail, because the harness (Textual, httpx, the asyncio-based tools and the
agent loop) is asyncio-only.  Pin the backend to asyncio so the suite is
deterministic regardless of what else is installed.
"""
from __future__ import annotations

import pytest


@pytest.fixture
def anyio_backend() -> str:
    """Pin every ``@pytest.mark.anyio`` test to the asyncio backend."""
    return "asyncio"
