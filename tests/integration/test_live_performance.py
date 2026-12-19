"""Live performance measurements against a running Basalt server (opt-in).

Enabled with ``LOCAL_AGENT_LIVE=1``.  Spec §15 requires measuring
time-to-first-token, streaming rate, and the agent-mode memory delta;
those need a real server, so they live here rather than in the offline
``test_performance.py``.  Ceilings are generous regression guards — the
measured values are recorded in HANDOVER.md.

    LOCAL_AGENT_LIVE=1 LOCAL_AGENT_BASE_URL=http://127.0.0.1:8080 \
        .venv/bin/python -m pytest tests/integration/test_live_performance.py -q -s
"""
from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

import pytest

from model.schemas import ChatMessage, ModelEventKind

LIVE = os.environ.get("LOCAL_AGENT_LIVE") == "1"
BASE_URL = os.environ.get("LOCAL_AGENT_BASE_URL", "http://127.0.0.1:8080")

pytestmark = pytest.mark.skipif(
    not LIVE, reason="set LOCAL_AGENT_LIVE=1 to run live performance tests"
)


def _rss_kb() -> int:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


@pytest.fixture
def configured_base_url():
    import model.client as client_mod

    original = client_mod._settings.base_url
    client_mod.configure_model_client(BASE_URL)
    yield
    client_mod.configure_model_client(original)


@pytest.mark.anyio
async def test_live_ttft_and_stream_rate(configured_base_url):
    """Time-to-first-token and streaming rate for a chat-only turn
    (spec §15 performance).  Prints measured values; asserts only
    generous regression ceilings."""
    from model.client import list_models, stream_chat_completion

    models = await list_models(timeout=5.0)
    model_id = models[0].id

    prompt = [
        ChatMessage.create(
            "user",
            "Count from 1 to 30, one number per line, no other text.",
        )
    ]
    start = time.perf_counter()
    first_event_at: float | None = None
    first_content_at: float | None = None
    content_chars = 0
    async for event in stream_chat_completion(prompt, model=model_id, max_tokens=1024):
        now = time.perf_counter()
        if first_event_at is None:
            first_event_at = now
        if event.kind == ModelEventKind.CONTENT_DELTA:
            if first_content_at is None:
                first_content_at = now
            content_chars += len(event.text or "")
    total = time.perf_counter() - start

    assert first_event_at is not None, "server streamed no events"
    ttft = first_event_at - start
    content_ttft = (first_content_at - start) if first_content_at else None
    rate = (content_chars / total) if total > 0 and content_chars else 0.0
    print(
        f"\n[LIVE PERF] TTFT {ttft:.2f}s"
        + (f", content-TTFT {content_ttft:.2f}s" if content_ttft else "")
        + f", stream {rate:.0f} chars/s, {content_chars} chars in {total:.2f}s"
    )
    # Generous ceilings (local model, cold cache possible).
    assert ttft < 60.0, f"TTFT {ttft:.1f}s exceeds 60s ceiling"
    assert content_chars > 0, "model streamed no content"


@pytest.mark.anyio
async def test_live_agent_turn_memory_and_latency(configured_base_url, tmp_path):
    """Agent-mode turn with one read-only tool call: wall-clock latency
    and RSS delta vs. the pre-turn baseline (spec §15)."""
    from agent.loop import run_agent
    from agent.state import AgentConfig
    from model.client import list_models
    from storage.sessions import Session

    (tmp_path / "perf-note.txt").write_text("perf-marker-123\n")
    models = await list_models(timeout=5.0)
    session = Session(
        id="live-perf",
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
    before = _rss_kb()
    start = time.perf_counter()
    result = await run_agent(
        session,
        "Use the read_file tool to read perf-note.txt in the workspace, "
        "then tell me the marker text it contains.",
        config,
        lambda event: None,
        asyncio.Event(),
        workspace=tmp_path,
    )
    elapsed = time.perf_counter() - start
    after = _rss_kb()
    delta_mb = max(0, after - before) / 1024.0

    assert result.status == "completed", result.error
    assert result.tool_calls >= 1, "model did not use the read_file tool"
    assert "perf-marker-123" in (result.content or "")
    print(f"\n[LIVE PERF] agent turn {elapsed:.1f}s, RSS delta {delta_mb:.1f} MiB")
    # Generous ceilings (first turn may load tool registry + prompts).
    assert elapsed < 180.0, f"agent turn {elapsed:.0f}s exceeds 180s ceiling"
    assert delta_mb < 100.0, f"agent-turn RSS delta {delta_mb:.0f} MiB exceeds 100 MiB"