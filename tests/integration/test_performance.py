"""Performance profiling smoke tests (spec §15, step 7).

Spec §15: "Measure memory; do not claim unmeasured targets."  These
tests *measure* real values (resident set size, tool latency) and assert
generous ceilings so regressions are caught without inventing numbers.
The measured values are recorded in HANDOVER.md §6f.  Live-server
metrics (time-to-first-token, streaming t/s) need ``LOCAL_AGENT_LIVE=1``
and are deliberately not claimed here.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from model.schemas import ModelInfo


def _rss_kb() -> int:
    """Current resident set size in KiB (Linux; 0 elsewhere)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


@pytest.mark.anyio
async def test_chat_startup_rss_is_bounded(tmp_path, monkeypatch):
    """Idle/chat startup stays light: no browser, no shell, no model
    worker (spec §4/§15).  Measures actual RSS and asserts a generous
    ceiling; the value is logged for HANDOVER."""
    import ui.chat as chat_module
    from app.application import Application, Services
    from config_loader.loader import load_config
    from memory.manager import MemoryStore
    from storage.database import initialize_database
    from storage.sessions import SessionStore
    from ui.chat import ChatApp

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    db_path = tmp_path / "agent.db"
    db = initialize_database(db_path)
    config = load_config()
    config.app.data_dir = tmp_path
    host = Application(
        services=Services(
            config=config, db=db, store=SessionStore(db), memory=MemoryStore(db)
        )
    )
    before = _rss_kb()
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        after = _rss_kb()
        # Chat mode must not have spawned any worker resources.
        assert "browser_worker" not in getattr(app, "_turn_resources", {})
        # Generous ceiling: the whole Textual app + services under 200 MiB
        # of RSS, and startup growth under 120 MiB.  (Measured values go
        # in HANDOVER; do not tighten without re-measuring.)
        assert after < 200 * 1024, f"RSS {after} KiB exceeds 200 MiB ceiling"
        growth = max(0, after - before)
        assert growth < 120 * 1024, f"startup growth {growth} KiB exceeds 120 MiB"
    db.close()


@pytest.mark.anyio
async def test_tool_call_latency_is_bounded(tmp_path):
    """A local filesystem tool call completes quickly offline (spec §15
    tool-call latency).  No process spawns for read_file."""
    from tools.filesystem import ReadFileTool
    from tools.protocol import ToolContext

    (tmp_path / "f.txt").write_text("hello\n" * 10)
    tool = ReadFileTool()
    context = ToolContext(session_id="s", workspace=tmp_path, cancel_event=asyncio.Event())
    start = time.perf_counter()
    result = await tool.execute({"path": "f.txt"}, context)
    elapsed = time.perf_counter() - start
    assert result.ok
    assert elapsed < 1.0, f"read_file took {elapsed:.3f}s"


@pytest.mark.anyio
async def test_agent_turn_leaves_no_network_resources(tmp_path, monkeypatch):
    """After an agent turn that used tools, no HTTP client or browser
    worker survives on the turn's context (RAM discipline, spec §15)."""
    import agent.loop as loop_mod
    from tests.integration.test_agent_loop import (
        content_events,
        install_recording_stream,
        make_config,
        make_session,
        tool_call_events,
    )
    from tools.protocol import ToolContext

    (tmp_path / "note.txt").write_text("content\n")
    install_recording_stream(
        monkeypatch,
        [
            tool_call_events("read_file", {"path": "note.txt"}, call_id="c1"),
            content_events("done"),
        ],
    )

    # Record every ToolContext the turn creates, then verify none still
    # holds a network resource afterwards.
    contexts: list[ToolContext] = []
    real_context = loop_mod.ToolContext

    def factory(**kw):
        ctx = real_context(**kw)
        contexts.append(ctx)
        return ctx

    monkeypatch.setattr(loop_mod, "ToolContext", factory)

    session = make_session()
    result = await loop_mod.run_agent(
        session,
        "read note.txt",
        make_config(),
        lambda e: None,
        asyncio.Event(),
        workspace=tmp_path,
    )
    assert result.status == loop_mod.STATUS_COMPLETED
    assert contexts, "turn created no ToolContext"
    for ctx in contexts:
        assert ctx.extra.get("http_client") is None
        assert ctx.extra.get("browser_worker") is None