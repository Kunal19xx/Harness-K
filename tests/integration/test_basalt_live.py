"""Live smoke test against a running Basalt server (opt-in).

Enabled with ``LOCAL_AGENT_LIVE=1``.  By default this file is skipped so the
offline test suite never requires a server.

    LOCAL_AGENT_LIVE=1 LOCAL_AGENT_BASE_URL=http://127.0.0.1:8080 \
        .venv/bin/python -m pytest tests/integration/test_basalt_live.py
"""
from __future__ import annotations

import os

import pytest

from model.schemas import ChatMessage, ModelEventKind

LIVE = os.environ.get("LOCAL_AGENT_LIVE") == "1"
BASE_URL = os.environ.get("LOCAL_AGENT_BASE_URL", "http://127.0.0.1:8080")

pytestmark = pytest.mark.skipif(
    not LIVE, reason="set LOCAL_AGENT_LIVE=1 to run live Basalt tests"
)


@pytest.fixture
def configured_base_url():
    import model.client as client_mod

    original = client_mod._settings.base_url
    client_mod.configure_model_client(BASE_URL)
    yield
    client_mod.configure_model_client(original)


@pytest.mark.anyio
async def test_live_list_models(configured_base_url):
    from model.client import list_models

    models = await list_models(timeout=5.0)
    assert models, "server returned no models"
    assert all(isinstance(m.id, str) and m.id for m in models)


@pytest.mark.anyio
async def test_live_stream(configured_base_url):
    from model.client import list_models, stream_chat_completion

    models = await list_models(timeout=5.0)
    model_id = models[0].id

    content_parts = []
    async for event in stream_chat_completion(
        [ChatMessage.create("user", "Reply with exactly the word: pong")],
        model=model_id,
        max_tokens=2048,
    ):
        if event.kind == ModelEventKind.CONTENT_DELTA:
            content_parts.append(event.text)

    content = "".join(content_parts).strip()
    assert content, "live model returned no content"


@pytest.mark.anyio
async def test_live_agent_tool_call(configured_base_url, tmp_path):
    """Full agent turn: the model must call read_file and report the
    marker stored in the workspace file."""
    import asyncio
    import time

    from agent.loop import run_agent
    from agent.state import AgentConfig
    from model.client import list_models
    from storage.sessions import Session

    (tmp_path / "live-note.txt").write_text("The secret is: banana-42")
    models = await list_models(timeout=5.0)
    session = Session(
        id="live-agent",
        title=None,
        created_at=time.time(),
        updated_at=time.time(),
        model=models[0].id,
        system_prompt_id=None,
        settings_json="{}",
    )
    config = AgentConfig(
        max_steps=4,
        max_tool_calls=6,
        enabled_tools=["read_file", "list_directory", "search_files"],
    )
    result = await run_agent(
        session,
        "Use the read_file tool to read live-note.txt in the workspace, "
        "then tell me the secret it contains.",
        config,
        lambda event: None,
        asyncio.Event(),
        workspace=tmp_path,
    )
    assert result.status == "completed", result.error
    assert result.tool_calls >= 1, "model did not use the read_file tool"
    assert "banana-42" in (result.content or "")


@pytest.mark.anyio
async def test_live_agent_run_command(configured_base_url, tmp_path):
    """Full agent turn through the Bubblewrap sandbox: the model runs a
    command via ``run_command`` and reports its output.  Requires a working
    sandbox (skipped otherwise); uses ``approval_mode='auto'`` so the
    headless run is not blocked on an interactive approval prompt."""
    import asyncio
    import shutil
    import time

    from agent.loop import run_agent
    from agent.state import AgentConfig
    from model.client import list_models
    from sandbox.bubblewrap import validate_sandbox_environment
    from storage.sessions import Session

    if shutil.which("bwrap") is None:
        pytest.skip("bwrap not available for the live run_command test")
    check = validate_sandbox_environment()
    if not check.ok:
        pytest.skip(f"sandbox unavailable: {check.describe()}")

    (tmp_path / "live-cmd.txt").write_text("sandbox-marker-777")
    models = await list_models(timeout=5.0)
    session = Session(
        id="live-cmd",
        title=None,
        created_at=time.time(),
        updated_at=time.time(),
        model=models[0].id,
        system_prompt_id=None,
        settings_json="{}",
    )
    config = AgentConfig(
        max_steps=4,
        max_tool_calls=6,
        enabled_tools=["run_command"],
        approval_mode="auto",
    )
    result = await run_agent(
        session,
        "Use the run_command tool to execute this shell command in the "
        "sandbox: cat live-cmd.txt\nThen tell me the exact marker text it "
        "prints.",
        config,
        lambda event: None,
        asyncio.Event(),
        workspace=tmp_path,
    )
    assert result.status == "completed", result.error
    assert result.tool_calls >= 1, "model did not use the run_command tool"
    assert "sandbox-marker-777" in (result.content or "")

@pytest.mark.anyio
async def test_live_agent_write_file(configured_base_url, tmp_path):
    """Full agent turn with file modification: the model writes a file via
    ``write_file`` (approval_mode='auto' for the headless run) and the
    content lands atomically in the workspace (spec §6.6, Phase 4)."""
    import asyncio
    import time

    from agent.loop import run_agent
    from agent.state import AgentConfig
    from model.client import list_models
    from storage.sessions import Session

    models = await list_models(timeout=5.0)
    session = Session(
        id="live-write",
        title=None,
        created_at=time.time(),
        updated_at=time.time(),
        model=models[0].id,
        system_prompt_id=None,
        settings_json="{}",
    )
    config = AgentConfig(
        max_steps=4,
        max_tool_calls=6,
        approval_mode="auto",
        enabled_tools=["read_file", "list_directory", "search_files", "write_file"],
    )
    result = await run_agent(
        session,
        "Use the write_file tool to create a file named live-out.txt in the "
        "workspace containing exactly the line: write-marker-999",
        config,
        lambda event: None,
        asyncio.Event(),
        workspace=tmp_path,
    )
    assert result.status == "completed", result.error
    assert result.tool_calls >= 1, "model did not use the write_file tool"
    out = tmp_path / "live-out.txt"
    assert out.exists(), "write_file did not create the file"
    assert "write-marker-999" in out.read_text()
