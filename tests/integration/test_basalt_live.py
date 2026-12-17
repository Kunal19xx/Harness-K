"""Live smoke test against a running Basalt server (opt-in).

Enabled with ``LOCAL_AGENT_LIVE=1``.  By default this file is skipped so the
offline test suite never requires a server.

    LOCAL_AGENT_LIVE=1 LOCAL_AGENT_BASE_URL=http://127.0.0.1:800 \
        .venv/bin/python -m pytest tests/integration/test_basalt_live.py
"""
from __future__ import annotations

import os

import pytest

from model.schemas import ChatMessage, ModelEventKind

LIVE = os.environ.get("LOCAL_AGENT_LIVE") == "1"
BASE_URL = os.environ.get("LOCAL_AGENT_BASE_URL", "http://127.0.0.1:800")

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