"""Headless UI smoke tests for the migrated chat interface (spec §11, §15).

Uses Textual's Pilot; the model client is replaced with a fake stream so no
network access is required.
"""
from __future__ import annotations

import asyncio

import pytest

import ui.chat as chat_module
from app.application import Application, Services
from config_loader.loader import load_config
from model.schemas import ChatMessage, ModelEvent, ModelEventKind, ModelInfo, ToolCallDelta
from memory.manager import MemoryStore
from permissions.approval import ApprovalRequest
from storage.database import initialize_database
from storage.sessions import SessionStore
from ui.chat import ApprovalPrompt, ChatApp, Prompt
from ui.messages import AssistantMsg, SysMsg, ToolActivityMsg, UserMsg


def make_host(tmp_path):
    db_path = tmp_path / "agent.db"
    db = initialize_database(db_path)
    config = load_config()
    # Point config at the temp data dir without touching the user's real one.
    config.app.data_dir = tmp_path
    return Application(
        services=Services(
            config=config, db=db, store=SessionStore(db), memory=MemoryStore(db)
        )
    )


def fake_events():
    async def gen(*args, **kwargs):
        yield ModelEvent(kind=ModelEventKind.REASONING_DELTA, text="pondering ")
        yield ModelEvent(kind=ModelEventKind.CONTENT_DELTA, text="Hello ")
        yield ModelEvent(kind=ModelEventKind.CONTENT_DELTA, text="there")
        yield ModelEvent(kind=ModelEventKind.USAGE, usage={"prompt_tokens": 12, "completion_tokens": 2})
        yield ModelEvent(kind=ModelEventKind.TIMING, timing={"predicted_per_second": 30.0})
        yield ModelEvent(kind=ModelEventKind.FINISH, finish_reason="stop")

    return gen


@pytest.mark.anyio
async def test_send_message_renders_and_persists(tmp_path, monkeypatch):
    monkeypatch.setattr(chat_module, "stream_chat_completion", fake_events())

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)
        prompt.text = "hello"
        prompt.post_message(Prompt.Submit())

        # Wait for generation to start (the submit handler runs async),
        # then for it to finish.
        for _ in range(100):
            if app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)
        for _ in range(300):
            if not app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)

        assistants = list(app.query(AssistantMsg))
        assert len(assistants) == 1
        assert assistants[0].answer == "Hello there"
        assert assistants[0].thinking == "pondering "
        assert app.ctx_used == 14  # prompt + completion tokens from the fake usage
        assert app.last_tps == 30.0

        # Persisted to SQLite, not just the widget tree.
        session_id = host.services.store.get_last_session_id()
        session = host.services.store.load_session(session_id)
        roles = [m.role for m in session.messages]
        assert roles == ["user", "assistant"]

        # Status line shows the probed model.
        assert "test-model" in str(app.query_one("#status").render())


@pytest.mark.anyio
async def test_stop_before_answer_restores_prompt(tmp_path, monkeypatch):
    async def slow_stream(*args, **kwargs):
        stop = kwargs.get("stop_event")
        yield ModelEvent(kind=ModelEventKind.REASONING_DELTA, text="thinking...")
        if stop is not None:
            await stop.wait()
        yield ModelEvent(kind=ModelEventKind.CONTENT_DELTA, text="too late")

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(chat_module, "stream_chat_completion", slow_stream)
    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)
        prompt.text = "will it stop?"
        prompt.post_message(Prompt.Submit())
        for _ in range(100):  # wait for generation to start
            if app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)
        assert app.generating

        app.action_stop()
        for _ in range(200):
            if not app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)

        # No answer arrived: the user's text goes back into the prompt box
        # and nothing is persisted (baseline bchat behavior).
        assert app.query_one(Prompt).text == "will it stop?"
        assert not list(app.query(AssistantMsg))
        session = host.services.store.load_session(
            host.services.store.get_last_session_id()
        )
        assert session.messages == []


@pytest.mark.anyio
async def test_commands_and_history(tmp_path, monkeypatch):
    monkeypatch.setattr(chat_module, "stream_chat_completion", fake_events())

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)

        # /help prints usage without contacting the model.
        prompt.text = "/help"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        from ui.messages import SysMsg

        notices = list(app.query(SysMsg))
        assert notices and "Keys:" in notices[-1].message_text

        # /new creates a fresh session; the old one stays persisted.
        first_id = host.services.store.get_last_session_id()
        prompt.text = "/new"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        assert host.services.store.get_last_session_id() != first_id

        # Prompt history recall works (baseline behavior: commands are
        # remembered too, just like in bchat).
        prompt.remember("earlier prompt")
        assert prompt.hist == ["/help", "/new", "earlier prompt"]


@pytest.mark.anyio
async def test_agent_mode_runs_tools_and_persists(tmp_path, monkeypatch):
    import agent.loop as loop_mod

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "note.txt").write_text("agent note")

    calls = {"n": 0}

    async def fake(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            yield ModelEvent(
                kind=ModelEventKind.TOOL_CALL_DELTA,
                delta=ToolCallDelta(
                    index=0,
                    call_id="c1",
                    name="read_file",
                    arguments_fragment='{"path": "note.txt"}',
                ),
            )
            yield ModelEvent(kind=ModelEventKind.FINISH, finish_reason="tool_calls")
        else:
            yield ModelEvent(kind=ModelEventKind.CONTENT_DELTA, text="done reading")
            yield ModelEvent(kind=ModelEventKind.FINISH, finish_reason="stop")

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(loop_mod, "stream_chat_completion", fake)
    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    host.services.config.workspace.default_root = ws
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)

        prompt.text = "/agent"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        assert app.mode == "agent"
        assert "mode: agent" in str(app.query_one("#status").render())

        prompt.text = "read note.txt"
        prompt.post_message(Prompt.Submit())
        for _ in range(100):
            if app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)
        for _ in range(300):
            if not app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)

        assistants = list(app.query(AssistantMsg))
        assert assistants and assistants[-1].answer == "done reading"
        activities = list(app.query(ToolActivityMsg))
        assert activities and activities[0].tool_name == "read_file"
        assert "✓" in activities[0].message_text

        session = host.services.store.load_session(
            host.services.store.get_last_session_id()
        )
        roles = [m.role for m in session.messages]
        assert roles == ["user", "assistant", "tool", "assistant"]
        assert "agent note" in session.messages[2].content


@pytest.mark.anyio
async def test_temp_and_model_changes_apply_in_agent_mode(tmp_path, monkeypatch):
    """H-01: /temp and the probe's model choice must reach the agent loop,
    not just SQLite — run_agent reads model/settings from the in-memory
    session."""
    import agent.loop as loop_mod

    ws = tmp_path / "ws"
    ws.mkdir()
    captured: dict = {}

    async def fake(*args, **kwargs):
        captured["temperature"] = kwargs.get("temperature")
        captured["model"] = kwargs.get("model")
        yield ModelEvent(kind=ModelEventKind.CONTENT_DELTA, text="ok")
        yield ModelEvent(kind=ModelEventKind.FINISH, finish_reason="stop")

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(loop_mod, "stream_chat_completion", fake)
    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    host.services.config.workspace.default_root = ws
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)

        prompt.text = "/agent"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()

        prompt.text = "/temp 0.9"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        assert app.temp == 0.9

        prompt.text = "hi"
        prompt.post_message(Prompt.Submit())
        for _ in range(100):
            if app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)
        for _ in range(300):
            if not app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)

        # The agent turn ran with the UI's temperature, not the default.
        assert captured.get("temperature") == 0.9
        # H-01: the in-memory session (what run_agent reads) is in sync.
        assert app.session.settings.get("temp") == 0.9
        # The probe auto-selected test-model; UI and session agree, and the
        # turn used it.
        assert app.model == "test-model"
        assert app.session.model == "test-model"
        assert captured.get("model") == "test-model"


@pytest.mark.anyio
async def test_agent_steps_render_separate_bubbles(tmp_path, monkeypatch):
    """H-02: narration from intermediate steps must not be merged into the
    final answer — each model step renders its own bubble."""
    import agent.loop as loop_mod

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "note.txt").write_text("agent note")
    calls = {"n": 0}

    async def fake(*args, **kwargs):
        calls["n"] += 1
        await asyncio.sleep(0.01)
        if calls["n"] == 1:
            yield ModelEvent(kind=ModelEventKind.CONTENT_DELTA, text="Let me read the file.")
            yield ModelEvent(
                kind=ModelEventKind.TOOL_CALL_DELTA,
                delta=ToolCallDelta(
                    index=0,
                    call_id="c1",
                    name="read_file",
                    arguments_fragment='{"path": "note.txt"}',
                ),
            )
            yield ModelEvent(kind=ModelEventKind.FINISH, finish_reason="tool_calls")
        else:
            yield ModelEvent(
                kind=ModelEventKind.CONTENT_DELTA, text="The note says: agent note"
            )
            yield ModelEvent(kind=ModelEventKind.FINISH, finish_reason="stop")

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(loop_mod, "stream_chat_completion", fake)
    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    host.services.config.workspace.default_root = ws
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)

        prompt.text = "/agent"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        prompt.text = "read note.txt"
        prompt.post_message(Prompt.Submit())
        for _ in range(100):
            if app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)
        for _ in range(300):
            if not app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)

        # Before H-02 both steps' text landed in one merged bubble; now each
        # step keeps its own bubble with its own answer.
        answers = [a.answer for a in app.query(AssistantMsg)]
        assert answers == ["Let me read the file.", "The note says: agent note"]


@pytest.mark.anyio
async def test_agent_turn_keeps_work_when_tools_ran_but_answer_empty(tmp_path, monkeypatch):
    """H-03: when tools ran and had real effects, an empty final answer must
    not roll the whole turn back (the old behaviour deleted the user prompt
    and all tool work)."""
    import agent.loop as loop_mod

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "note.txt").write_text("agent note")
    calls = {"n": 0}

    async def fake(*args, **kwargs):
        calls["n"] += 1
        await asyncio.sleep(0.01)
        if calls["n"] == 1:
            yield ModelEvent(
                kind=ModelEventKind.TOOL_CALL_DELTA,
                delta=ToolCallDelta(
                    index=0,
                    call_id="c1",
                    name="read_file",
                    arguments_fragment='{"path": "note.txt"}',
                ),
            )
            yield ModelEvent(kind=ModelEventKind.FINISH, finish_reason="tool_calls")
        else:
            # Finish with no content: nothing usable for the answer.
            yield ModelEvent(kind=ModelEventKind.FINISH, finish_reason="stop")

    monkeypatch.setattr(loop_mod, "stream_chat_completion", fake)

    host = make_host(tmp_path)
    host.services.config.workspace.default_root = ws
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)
        prompt.text = "/agent"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        prompt.text = "read note.txt"
        prompt.post_message(Prompt.Submit())
        for _ in range(100):
            if app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)
        for _ in range(300):
            if not app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)

        # The tool ran and its result is kept — no rollback.
        session = host.services.store.load_session(
            host.services.store.get_last_session_id()
        )
        roles = [m.role for m in session.messages]
        assert roles == ["user", "assistant", "tool", "assistant"]
        assert "agent note" in session.messages[2].content
        # The user's prompt was NOT put back in the box, and the user
        # message widget is still rendered.
        assert app.query_one(Prompt).text == ""
        assert list(app.query(UserMsg))


@pytest.mark.anyio
async def test_agent_command_requires_approval_and_deny_blocks(tmp_path, monkeypatch):
    """A run_command call must surface the approval prompt; denying it blocks
    execution (spec §6.12).  The deny path needs no sandbox."""
    import agent.loop as loop_mod
    from ui.chat import ApprovalPrompt

    ws = tmp_path / "ws"
    ws.mkdir()

    calls = {"n": 0}

    async def fake(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            yield ModelEvent(
                kind=ModelEventKind.TOOL_CALL_DELTA,
                delta=ToolCallDelta(
                    index=0,
                    call_id="c1",
                    name="run_command",
                    arguments_fragment='{"command": "echo hi"}',
                ),
            )
            yield ModelEvent(kind=ModelEventKind.FINISH, finish_reason="tool_calls")
        else:
            yield ModelEvent(kind=ModelEventKind.CONTENT_DELTA, text="ok, skipped")
            yield ModelEvent(kind=ModelEventKind.FINISH, finish_reason="stop")

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(loop_mod, "stream_chat_completion", fake)
    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    host.services.config.workspace.default_root = ws
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)

        prompt.text = "/agent"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        assert "run_command" in app._enabled_tool_names()

        prompt.text = "run echo hi"
        prompt.post_message(Prompt.Submit())
        # Wait for the approval prompt to appear.
        approval_widget = None
        for _ in range(200):
            widgets = list(app.query(ApprovalPrompt))
            if widgets:
                approval_widget = widgets[0]
                break
            await pilot.pause()
            await asyncio.sleep(0.01)
        assert approval_widget is not None, "approval prompt was not shown"
        assert "run_command" in approval_widget.request.describe()

        # Deny the action.
        await pilot.click("#approval-deny")
        for _ in range(400):
            if not app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)

        # The tool result is a denial and the model wraps up.
        assistants = list(app.query(AssistantMsg))
        assert assistants and assistants[-1].answer == "ok, skipped"
        denied = [a for a in app.query(ToolActivityMsg) if "⛔" in a.message_text]
        assert denied, "denied tool activity was not rendered"
        session = host.services.store.load_session(
            host.services.store.get_last_session_id()
        )
        tool_msgs = [m for m in session.messages if m.role == "tool"]
        assert tool_msgs and "approval denied" in tool_msgs[0].content


def _approval_run_setup(tmp_path, monkeypatch):
    """Wire a fake model stream that requests one ``run_command`` call, so an
    approval prompt appears in agent mode.  Returns ``(host, app)``; the
    caller drives Pilot inside ``app.run_test()``.
    """
    import agent.loop as loop_mod

    ws = tmp_path / "ws"
    ws.mkdir()

    async def fake(*args, **kwargs):
        yield ModelEvent(
            kind=ModelEventKind.TOOL_CALL_DELTA,
            delta=ToolCallDelta(
                index=0,
                call_id="c1",
                name="run_command",
                arguments_fragment='{"command": "echo hi"}',
            ),
        )
        yield ModelEvent(kind=ModelEventKind.FINISH, finish_reason="tool_calls")

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(loop_mod, "stream_chat_completion", fake)
    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    host.services.config.workspace.default_root = ws
    return host, ChatApp(host)


async def _submit_and_wait_for_approval(app, pilot):
    """Enter agent mode, submit a prompt, and wait for the approval prompt."""
    from ui.chat import ApprovalPrompt

    prompt = app.query_one(Prompt)
    prompt.text = "/agent"
    prompt.post_message(Prompt.Submit())
    await pilot.pause()
    assert "run_command" in app._enabled_tool_names()
    prompt.text = "run echo hi"
    prompt.post_message(Prompt.Submit())
    approval_widget = None
    for _ in range(200):
        widgets = list(app.query(ApprovalPrompt))
        if widgets:
            approval_widget = widgets[0]
            break
        await pilot.pause()
        await asyncio.sleep(0.01)
    assert approval_widget is not None, "approval prompt was not shown"
    return approval_widget


@pytest.mark.anyio
async def test_esc_during_pending_approval_dismisses_prompt(tmp_path, monkeypatch):
    """Review #40: Esc during a pending approval cancels the run, removes the
    approval prompt, and leaves the session coherent (no orphaned tool_calls).
    """
    from ui.chat import ApprovalPrompt

    host, app = _approval_run_setup(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        await _submit_and_wait_for_approval(app, pilot)
        await pilot.press("escape")
        for _ in range(400):
            if not app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)
        assert not app.generating
        assert not list(app.query(ApprovalPrompt)), "approval prompt was not dismissed"

    # Whatever rollback/closing happened, the persisted session must not
    # contain an assistant tool_call group without matching tool results.
    session = host.services.store.load_session(
        host.services.store.get_last_session_id()
    )
    answered = {m.tool_call_id for m in session.messages if m.role == "tool"}
    for m in session.messages:
        if m.role == "assistant" and m.metadata and m.metadata.get("tool_calls"):
            call_ids = {c["id"] for c in m.metadata["tool_calls"]}
            assert call_ids <= answered


@pytest.mark.anyio
async def test_ctrl_q_during_pending_approval_does_not_hang(tmp_path, monkeypatch):
    """Review #5: Ctrl+Q (the built-in quit binding) during a pending approval
    must not hang or leak: the app exits cleanly, and the cleanup the
    production shutdown path runs resolves the pending decision as a denial
    and cancels the run task.
    """
    host, app = _approval_run_setup(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        widget = await _submit_and_wait_for_approval(app, pilot)
        future = widget.decision_future
        assert future is not None and not future.done()
        await pilot.press("ctrl+q")
        await pilot.pause()

    # The production shutdown path (shutdown_application) runs cleanup after
    # the Textual app exits; replicate that here.
    await app.cleanup()
    assert future.done()
    assert future.result() is False  # a pending approval resolves as denial
    assert not app._pending_approvals
    assert app._task is None or app._task.done() or app._task.cancelled()


@pytest.mark.anyio
async def test_write_file_approval_shows_diff_and_approve_writes(tmp_path, monkeypatch):
    """Step 4: a write_file approval must render the diff preview in the
    prompt; approving writes the file (spec §6.6/§6.12, Phase 4)."""
    import agent.loop as loop_mod
    from ui.chat import ApprovalPrompt

    ws = tmp_path / "ws"
    ws.mkdir()

    calls = {"n": 0}

    async def fake(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            yield ModelEvent(
                kind=ModelEventKind.TOOL_CALL_DELTA,
                delta=ToolCallDelta(
                    index=0,
                    call_id="c1",
                    name="write_file",
                    arguments_fragment='{"path": "out.txt", "content": "hello from agent\\n"}',
                ),
            )
            yield ModelEvent(kind=ModelEventKind.FINISH, finish_reason="tool_calls")
        else:
            yield ModelEvent(kind=ModelEventKind.CONTENT_DELTA, text="written")
            yield ModelEvent(kind=ModelEventKind.FINISH, finish_reason="stop")

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(loop_mod, "stream_chat_completion", fake)
    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    host.services.config.workspace.default_root = ws
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)

        prompt.text = "/agent"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        assert "write_file" in app._enabled_tool_names()

        prompt.text = "write out.txt"
        prompt.post_message(Prompt.Submit())
        approval_widget = None
        for _ in range(200):
            widgets = list(app.query(ApprovalPrompt))
            if widgets:
                approval_widget = widgets[0]
                break
            await pilot.pause()
            await asyncio.sleep(0.01)
        assert approval_widget is not None, "approval prompt was not shown"
        # The diff preview renders in the prompt, derived from the exact args.
        preview = app.query_one("#approval-preview")
        assert "+hello from agent" in str(preview.render())
        assert "write_file" in approval_widget.request.describe()

        await pilot.click("#approval-approve")
        for _ in range(400):
            if not app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)

        assert (ws / "out.txt").read_text() == "hello from agent\n"
        assistants = list(app.query(AssistantMsg))
        assert assistants and assistants[-1].answer == "written"


@pytest.mark.anyio
async def test_skills_command_lists_toggles_and_indicates(tmp_path, monkeypatch):
    """Step 5: /skills discovers manifests, toggles per-session selection,
    and the status line shows active skills (spec §11)."""
    from ui.messages import SysMsg

    root = tmp_path / "skills"
    d = root / "demo"
    d.mkdir(parents=True)
    (d / "SKILL.toml").write_text(
        'name = "demo"\nversion = "0.1.0"\ndescription = "demo skill"\n'
        'entry_instruction = "instructions.md"\ntools = ["read_file"]\n'
    )
    (d / "instructions.md").write_text("body")

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    host.services.config.skills.roots = [root]
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)

        prompt.text = "/skills"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        notices = [m.message_text for m in app.query(SysMsg)]
        listing = next((t for t in notices if "demo" in t and "v0.1.0" in t), None)
        assert listing is not None, "skill listing not rendered"
        assert "demo skill" in listing
        assert "read_file" in listing  # suggested-tools note

        # Toggle selection on.
        prompt.text = "/skills demo"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        assert app._enabled_skills == ["demo"]
        assert app._agent_config().enabled_skills == ["demo"]
        status_text = str(app.query_one("#status").render())
        assert "skills: demo" in status_text

        # Toggle off.
        prompt.text = "/skills demo"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        assert app._enabled_skills == []

        # Unknown skill is reported, not silently accepted.
        prompt.text = "/skills ghost"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        notices = [m.message_text for m in app.query(SysMsg)]
        assert any("Unknown skill: ghost" in t for t in notices)


@pytest.mark.anyio
async def test_tools_command_lists_network_tools_when_enabled(tmp_path, monkeypatch):
    """/tools reflects the [tools] gate as agent-mode configuration: the
    http/browser names appear in the chat-mode listing only when their
    toggles are on (step 6); chat mode never reports them as enabled."""
    monkeypatch.setattr(chat_module, "stream_chat_completion", fake_events())

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    # Off by default: network tools are not configured.
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)
        from ui.messages import SysMsg

        prompt.text = "/tools"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        notices = [m.message_text for m in app.query(SysMsg)]
        # Chat mode never reports tools as enabled ...
        assert any("no tools are enabled" in t for t in notices)
        # ... and the gates that are off keep their names out entirely.
        listing = next(t for t in notices if "Configured for agent mode" in t)
        assert "http_request" not in listing
        assert "browser_open" not in listing

    # Now enable both groups.
    (tmp_path / "on").mkdir()
    host2 = make_host(tmp_path / "on")
    host2.services.config.tools.http = True
    host2.services.config.tools.browser = True
    app2 = ChatApp(host2)
    async with app2.run_test() as pilot:
        await pilot.pause()
        prompt = app2.query_one(Prompt)
        from ui.messages import SysMsg

        prompt.text = "/tools"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        notices = [m.message_text for m in app2.query(SysMsg)]
        # Still chat mode: the names show up only behind the agent-mode
        # caveat, never as "Enabled tools".
        assert any("no tools are enabled" in t for t in notices)
        listing = next(t for t in notices if "Configured for agent mode" in t)
        assert "http_request" in listing
        for name in ("browser_open", "browser_click", "browser_type", "browser_extract", "browser_close"):
            assert name in listing


@pytest.mark.anyio
async def test_tools_command_in_chat_mode_reports_no_enabled_tools(tmp_path, monkeypatch):
    """Chat mode must never report tools as enabled (and never enable any);
    /tools shows the agent-mode configuration as information only."""
    monkeypatch.setattr(chat_module, "stream_chat_completion", fake_events())

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)
        from ui.messages import SysMsg

        def last_tools_listing():
            notices = [m.message_text for m in app.query(SysMsg)]
            matches = [
                t
                for t in notices
                if "Enabled tools" in t or "no tools are enabled" in t
            ]
            assert matches, "no /tools listing was rendered"
            return matches[-1]

        # Default mode is chat with the shipped [tools] gates on.
        assert app.mode == "chat"
        prompt.text = "/tools"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        listing = last_tools_listing()
        assert "Enabled tools" not in listing
        assert "no tools are enabled" in listing
        # Configured names appear only behind the agent-mode caveat.
        assert "Configured for agent mode" in listing
        assert "read_file" in listing and "run_command" in listing
        # Read-only: /tools changed neither mode nor config gates.
        assert app.mode == "chat"
        assert host.services.config.tools.filesystem is True
        assert host.services.config.tools.terminal is True

        # In agent mode the same gates read as actually enabled.
        prompt.text = "/agent"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        prompt.text = "/tools"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        listing = last_tools_listing()
        assert "Enabled tools:" in listing
        assert "read_file" in listing and "run_command" in listing

        # Back to chat: the mode-aware wording returns.
        prompt.text = "/chat"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        prompt.text = "/tools"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        listing = last_tools_listing()
        assert "Enabled tools" not in listing
        assert "no tools are enabled" in listing
        assert app.mode == "chat"


@pytest.mark.anyio
async def test_chat_mode_request_carries_no_tools(tmp_path, monkeypatch):
    """The chat-mode wire request must carry no tool schemas at all,
    regardless of what /tools prints: chat mode sends no tools."""
    captured: dict = {}

    async def fake(*args, **kwargs):
        captured.update(kwargs)
        yield ModelEvent(kind=ModelEventKind.CONTENT_DELTA, text="ok")
        yield ModelEvent(kind=ModelEventKind.FINISH, finish_reason="stop")

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(chat_module, "stream_chat_completion", fake)
    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)
        assert app.mode == "chat"

        prompt.text = "hello"
        prompt.post_message(Prompt.Submit())
        for _ in range(100):
            if app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)
        for _ in range(300):
            if not app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)

        assert captured, "the model was never called"
        assert "tools" not in captured


@pytest.mark.anyio
async def test_notes_command_crud(tmp_path, monkeypatch):
    """Step 7: /notes is user-managed memory CRUD (spec §6.14).  The agent
    never writes notes; the user adds, edits, deletes, and searches."""
    from ui.messages import SysMsg

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)

        # Empty listing offers the add syntax.
        prompt.text = "/notes"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        notices = [m.message_text for m in app.query(SysMsg)]
        assert any("No notes yet" in t for t in notices)

        # Add a note (title | content).
        prompt.text = "/notes add Deploy checklist | Always run migrations first."
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        notes = host.services.memory.list_notes()
        assert len(notes) == 1
        assert notes[0].title == "Deploy checklist"
        assert notes[0].content == "Always run migrations first."

        # Listing shows it with an id prefix.
        prompt.text = "/notes"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        notices = [m.message_text for m in app.query(SysMsg)]
        assert any(notes[0].id[:8] in t and "Deploy checklist" in t for t in notices)

        # Search finds it.
        prompt.text = "/notes search migrations"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        notices = [m.message_text for m in app.query(SysMsg)]
        assert any("Matching notes" in t for t in notices)

        # Edit by id prefix.
        prompt.text = f"/notes edit {notes[0].id[:8]} | Run migrations then smoke test."
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        updated = host.services.memory.get_note(notes[0].id)
        assert updated.content == "Run migrations then smoke test."
        assert updated.title == "Deploy checklist"  # title unchanged

        # Delete by id prefix.
        prompt.text = f"/notes del {notes[0].id[:8]}"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        assert host.services.memory.count_notes() == 0


@pytest.mark.anyio
async def test_notes_disabled_when_memory_off(tmp_path, monkeypatch):
    """/notes reports the toggle when [tools].memory is false."""
    from ui.messages import SysMsg

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    host.services.config.tools.memory = False
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)
        prompt.text = "/notes add x | y"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        notices = [m.message_text for m in app.query(SysMsg)]
        assert any("Memory is disabled" in t for t in notices)
        assert host.services.memory.count_notes() == 0


@pytest.mark.anyio
async def test_rename_and_sessions_management(tmp_path, monkeypatch):
    """Step 7: /rename retitles the open session; /sessions lists and
    deletes saved sessions (spec §16 Phase 7 session management)."""
    from ui.messages import SysMsg

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)

        # Rename the open session.
        open_id = app.session.id
        prompt.text = "/rename My important chat"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        assert host.services.store.load_session(open_id).title == "My important chat"

        # Listing marks the open session.
        prompt.text = "/sessions"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        notices = [m.message_text for m in app.query(SysMsg)]
        assert any("My important chat" in t and "(open)" in t for t in notices)

        # Delete a *different* session: the open one is untouched.
        other_id = host.services.store.create_session(title="disposable").id
        summaries = host.services.store.list_sessions(limit=15)
        idx = next(i for i, s in enumerate(summaries, 1) if s.id == other_id)
        prompt.text = f"/sessions del {idx}"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        assert app.session.id == open_id  # still open
        with pytest.raises(Exception):
            host.services.store.load_session(other_id)

        # Deleting the open session starts a fresh one.
        summaries = host.services.store.list_sessions(limit=15)
        idx = next(i for i, s in enumerate(summaries, 1) if s.id == open_id)
        prompt.text = f"/sessions del {idx}"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        assert app.session.id != open_id
        assert host.services.store.load_session(app.session.id) is not None


@pytest.mark.anyio
async def test_server_disconnect_rolls_back_and_restores_prompt(tmp_path, monkeypatch):
    """Spec §15: a server disconnect before any answer must not lose the
    user's prompt — the turn rolls back and the text returns to the box."""
    from errors import ModelUnavailable

    async def broken_stream(*args, **kwargs):
        raise ModelUnavailable(debug_detail="peer closed connection")
        yield  # pragma: no cover — makes this an async generator

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(chat_module, "stream_chat_completion", broken_stream)
    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)
        prompt.text = "important question"
        prompt.post_message(Prompt.Submit())
        await asyncio.sleep(0.05)  # let submit be processed
        await pilot.pause()
        for _ in range(200):  # wait for generation to settle
            if not app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)

        # Nothing arrived: rollback — prompt restored, nothing persisted.
        assert app.query_one(Prompt).text == "important question"
        assert not list(app.query(AssistantMsg))
        session = host.services.store.load_session(
            host.services.store.get_last_session_id()
        )
        assert session.messages == []


@pytest.mark.anyio
async def test_server_disconnect_after_partial_content_keeps_answer(tmp_path, monkeypatch):
    """Spec §15: a disconnect *after* partial content keeps the partial
    answer (with the error shown) instead of rolling the turn back."""
    from errors import ModelUnavailable

    async def half_broken_stream(*args, **kwargs):
        yield ModelEvent(kind=ModelEventKind.CONTENT_DELTA, text="partial answer")
        raise ModelUnavailable(debug_detail="peer closed connection")

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(chat_module, "stream_chat_completion", half_broken_stream)
    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)
        prompt.text = "partial question"
        prompt.post_message(Prompt.Submit())
        await asyncio.sleep(0.05)  # let submit be processed
        await pilot.pause()
        for _ in range(200):  # wait for generation to settle
            if not app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)

        msgs = list(app.query(AssistantMsg))
        assert len(msgs) == 1
        assert msgs[0].answer.strip() == "partial answer"
        assert msgs[0].err  # the disconnect is surfaced, not swallowed
        # The turn stays persisted (user message + partial assistant).
        session = host.services.store.load_session(
            host.services.store.get_last_session_id()
        )
        assert [m.role for m in session.messages] == ["user", "assistant"]


@pytest.mark.anyio
async def test_reload_replays_tool_activity_and_skips_blank_bubble(tmp_path):
    """Review #3: reloading a session must replay tool activity as widgets
    and must not render a blank assistant bubble for a tool-call-only
    message (the tool activity below already shows what happened)."""
    host = make_host(tmp_path)
    store = host.services.store
    session = store.create_session(title="tool replay")
    store.save_message(session.id, ChatMessage.create("user", "read the file"))
    store.save_message(
        session.id,
        ChatMessage.create(
            "assistant",
            "",
            metadata={
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ]
            },
        ),
    )
    store.save_message(
        session.id,
        ChatMessage.create(
            "tool",
            "file body",
            tool_call_id="c1",
            metadata={"name": "read_file", "ok": True},
        ),
    )
    store.save_message(session.id, ChatMessage.create("assistant", "Here is the file."))

    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()  # on_mount restores + renders the last session
        await pilot.pause()

        # The tool message replays as a tool-activity widget.
        activities = list(app.query(ToolActivityMsg))
        assert len(activities) == 1
        # The blank tool-call-only assistant message is skipped; only the
        # final answer renders as an assistant bubble.
        assistants = list(app.query(AssistantMsg))
        assert len(assistants) == 1
        assert assistants[0].answer.strip() == "Here is the file."
        # The user message renders too.
        assert len(list(app.query(UserMsg))) == 1


@pytest.mark.anyio
async def test_load_and_sessions_commands_with_tool_messages(tmp_path):
    """Test gap: /load and /sessions must work on a session containing tool
    messages — tool_call_id round-trips through storage, the tool activity
    replays, and no blank tool-call bubble renders."""
    host = make_host(tmp_path)
    store = host.services.store

    # Session with tool activity (created first).
    tool_session = store.create_session(title="tool chat")
    store.save_message(tool_session.id, ChatMessage.create("user", "read it"))
    store.save_message(
        tool_session.id,
        ChatMessage.create(
            "assistant",
            "",
            metadata={
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ]
            },
        ),
    )
    store.save_message(
        tool_session.id,
        ChatMessage.create(
            "tool", "file body", tool_call_id="c1",
            metadata={"name": "read_file", "ok": True},
        ),
    )
    store.save_message(tool_session.id, ChatMessage.create("assistant", "done"))
    # A later plain session: it becomes the restored ("last") one.
    plain_session = store.create_session(title="plain chat")
    store.save_message(plain_session.id, ChatMessage.create("user", "hi"))
    store.save_message(plain_session.id, ChatMessage.create("assistant", "hello"))

    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.pause()
        # on_mount restores the most recent session (the plain one).
        assert app.session is not None and app.session.id == plain_session.id

        prompt = app.query_one(Prompt)
        prompt.text = "/sessions"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        notices = [m.message_text for m in app.query(SysMsg)]
        assert any("tool chat" in t for t in notices)
        assert any("plain chat" in t for t in notices)

        # /load N switches to the tool session and replays its activity.
        summaries = store.list_sessions(limit=15)
        idx = next(i for i, s in enumerate(summaries, 1) if s.id == tool_session.id)
        prompt.text = f"/load {idx}"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        await pilot.pause()

        assert app.session.id == tool_session.id
        activities = list(app.query(ToolActivityMsg))
        assert len(activities) == 1
        assistants = list(app.query(AssistantMsg))
        assert len(assistants) == 1 and assistants[0].answer.strip() == "done"
        assert len(list(app.query(UserMsg))) == 1

    # tool_call_id round-trips through storage.
    reloaded = store.load_session(tool_session.id)
    tool_msgs = [m for m in reloaded.messages if m.role == "tool"]
    assert tool_msgs and tool_msgs[0].tool_call_id == "c1"


@pytest.mark.anyio
async def test_regen_removes_whole_tool_turn(tmp_path, monkeypatch):
    """Review #35: regenerating must remove the *entire* last turn (tool
    activity included), not just the final assistant bubble, so no tool
    message is orphaned in the persisted history or the transcript."""

    async def fake_stream(*args, **kwargs):
        yield ModelEvent(kind=ModelEventKind.CONTENT_DELTA, text="regenerated answer")
        yield ModelEvent(kind=ModelEventKind.FINISH, finish_reason="stop")

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(chat_module, "stream_chat_completion", fake_stream)
    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    store = host.services.store
    session = store.create_session(title="regen tool turn")
    store.save_message(session.id, ChatMessage.create("user", "do a thing"))
    store.save_message(
        session.id,
        ChatMessage.create(
            "assistant",
            "",
            metadata={
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ]
            },
        ),
    )
    store.save_message(
        session.id,
        ChatMessage.create(
            "tool", "file body", tool_call_id="c1",
            metadata={"name": "read_file", "ok": True},
        ),
    )
    store.save_message(session.id, ChatMessage.create("assistant", "old answer"))

    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.pause()
        # Sanity: the session loaded with the full tool turn.
        assert [m.role for m in app.session.messages] == [
            "user",
            "assistant",
            "tool",
            "assistant",
        ]

        await app.action_regen()
        for _ in range(200):  # wait for the regenerated answer to settle
            if not app.generating:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)
        await pilot.pause()

        # The whole turn (assistant tool-call + tool result + old answer) is
        # gone; a fresh assistant answer to the same user prompt remains.
        assert [m.role for m in app.session.messages] == ["user", "assistant"]
        assert app.session.messages[-1].content == "regenerated answer"
        # And the persisted history matches — no orphaned tool message.
        persisted = store.load_session(app.session.id)
        assert [m.role for m in persisted.messages] == ["user", "assistant"]


def test_default_enabled_skills_initialized_from_config(tmp_path):
    # M-11: the app's skill selection starts from [skills].default_enabled
    # instead of an empty in-memory list.
    host = make_host(tmp_path)
    host.services.config.skills.default_enabled = ["code-review"]
    app = ChatApp(host)
    assert app._enabled_skills == ["code-review"]


def test_default_enabled_skills_empty_by_default(tmp_path):
    host = make_host(tmp_path)
    app = ChatApp(host)
    assert app._enabled_skills == []


# ---------------------------------------------------------------- M-10


def _make_ws_host(tmp_path):
    """Host whose workspace is a temp dir (for write-approval tests)."""
    host = make_host(tmp_path)
    ws = tmp_path / "ws"
    (ws / "sub").mkdir(parents=True)
    host.services.config.workspace.default_root = ws
    return host, ws


def _write_request(rid: str, path: str, tool: str = "write_file") -> ApprovalRequest:
    args = {"path": path, "content": "x"} if tool != "apply_patch" else {"path": path, "patch": "--- a\n"}
    return ApprovalRequest(
        request_id=rid, tool_name=tool, arguments=args, reason="test write", risk="medium"
    )


async def _wait_pending(app, timeout_ticks: int = 30) -> None:
    for _ in range(timeout_ticks):
        await asyncio.sleep(0.01)
        if app._pending_approvals:
            return
    raise AssertionError("no approval prompt appeared")


def test_write_scope_dir(tmp_path):
    # M-10 scope resolution: write tools only, resolved inside the roots.
    from ui.chat import ChatApp

    host, ws = _make_ws_host(tmp_path)
    app = ChatApp(host)
    scope = app._write_scope_dir(_write_request("r1", "sub/a.txt"))
    assert scope == (ws / "sub").resolve()
    # apply_patch scopes to the base directory itself.
    scope = app._write_scope_dir(_write_request("r2", "sub", tool="apply_patch"))
    assert scope == (ws / "sub").resolve()
    # Non-write tools never qualify.
    assert app._write_scope_dir(_write_request("r3", "sub/a.txt", tool="run_command")) is None
    # Paths outside the authorized roots fail closed.
    outside = ApprovalRequest(
        request_id="r4", tool_name="write_file",
        arguments={"path": "/etc/passwd", "content": "x"}, reason="t", risk="medium",
    )
    assert app._write_scope_dir(outside) is None
    # Missing path argument fails closed.
    no_path = ApprovalRequest(
        request_id="r5", tool_name="write_file", arguments={}, reason="t", risk="medium"
    )
    assert app._write_scope_dir(no_path) is None


@pytest.mark.anyio
async def test_approval_keybinding_y_approves(tmp_path):
    # M-10: the prompt auto-focuses; "y" approves without the mouse.
    host, _ws = _make_ws_host(tmp_path)
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        task = asyncio.create_task(
            app.handle_approval_request(_write_request("r1", "sub/a.txt"))
        )
        await _wait_pending(app)
        assert isinstance(app.focused, ApprovalPrompt)
        await pilot.press("y")
        result = await asyncio.wait_for(task, timeout=5)
        assert result.approved is True
        assert not app._pending_approvals


@pytest.mark.anyio
async def test_approval_keybinding_n_denies(tmp_path):
    host, _ws = _make_ws_host(tmp_path)
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        task = asyncio.create_task(
            app.handle_approval_request(_write_request("r1", "sub/a.txt"))
        )
        await _wait_pending(app)
        await pilot.press("n")
        result = await asyncio.wait_for(task, timeout=5)
        assert result.approved is False


@pytest.mark.anyio
async def test_y_typing_not_stolen_while_input_focused(tmp_path):
    # M-10: the app-level y/n fallback must not steal keys from the input
    # box — typing "y" there must insert the character, not approve.
    host, _ws = _make_ws_host(tmp_path)
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        task = asyncio.create_task(
            app.handle_approval_request(_write_request("r1", "sub/a.txt"))
        )
        await _wait_pending(app)
        prompt = app.query_one(Prompt)
        prompt.focus()
        await pilot.pause()
        prompt.text = ""
        await pilot.press("y")
        await pilot.pause()
        assert prompt.text == "y"
        assert not task.done()  # still pending: the key was typed, not decided
        # The oldest-pending fallback action decides when nothing consumed
        # the key (app-level y/n route here).
        app.action_approve_pending()
        result = await asyncio.wait_for(task, timeout=5)
        assert result.approved is True


@pytest.mark.anyio
async def test_session_write_approval_always_button(tmp_path):
    # M-10: "Always in <dir>" pre-approves later writes under that exact
    # directory for this session only; other directories still prompt.
    host, ws = _make_ws_host(tmp_path)
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        task1 = asyncio.create_task(
            app.handle_approval_request(_write_request("r1", "sub/a.txt"))
        )
        await _wait_pending(app)
        # Write requests offer the session-scoped choice.
        btn = app.query_one("#approval-always")
        btn.press()
        result1 = await asyncio.wait_for(task1, timeout=5)
        assert result1.approved is True
        assert (ws / "sub").resolve() in app._session_write_approvals

        # Same directory: auto-approved without a prompt.
        result2 = await asyncio.wait_for(
            app.handle_approval_request(_write_request("r2", "sub/b.txt")), timeout=5
        )
        assert result2.approved is True
        assert "session approval" in result2.reason
        assert not app._pending_approvals

        # Different directory: still prompts.
        task3 = asyncio.create_task(
            app.handle_approval_request(_write_request("r3", "other/c.txt"))
        )
        await _wait_pending(app)
        assert app.query_one("#approval-always") is not None
        await pilot.press("n")
        result3 = await asyncio.wait_for(task3, timeout=5)
        assert result3.approved is False

        # /new clears the session scope.
        await app.action_new()
        assert app._session_write_approvals == set()


@pytest.mark.anyio
async def test_session_write_approval_non_write_tools_not_affected(tmp_path):
    # M-10: the session scope never applies to non-write tools, even when
    # the directory is pre-approved.
    host, ws = _make_ws_host(tmp_path)
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        app._session_write_approvals.add((ws / "sub").resolve())
        task = asyncio.create_task(
            app.handle_approval_request(
                ApprovalRequest(
                    request_id="r1", tool_name="run_command",
                    arguments={"command": "ls"}, reason="t", risk="high",
                )
            )
        )
        await _wait_pending(app)  # a command still prompts
        await pilot.press("n")
        result = await asyncio.wait_for(task, timeout=5)
        assert result.approved is False


@pytest.mark.anyio
async def test_yolo_command_toggles_and_resets_per_session(tmp_path, monkeypatch):
    """/yolo: session-scoped allow-all override (read/write/commands).

    Toggles in memory, overrides the per-run agent config's approval
    mode, shows in the status bar, and is cleared on every session
    boundary (/new, /load, deleting the open session).
    """
    monkeypatch.setattr(chat_module, "stream_chat_completion", fake_events())

    async def fake_list_models(*, timeout=3.0):
        return [ModelInfo(id="test-model")]

    monkeypatch.setattr(chat_module, "list_models", fake_list_models)

    host = make_host(tmp_path)
    app = ChatApp(host)
    async with app.run_test() as pilot:
        await pilot.pause()
        prompt = app.query_one(Prompt)
        base_mode = app.agent_cfg.approval_mode

        # Off by default; the per-run config mirrors [permissions].
        assert app.yolo is False
        assert app._agent_config().approval_mode == base_mode

        # Toggle ON: override visible in the agent config and status bar.
        prompt.text = "/yolo"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        assert app.yolo is True
        assert app._agent_config().approval_mode == "auto"
        status = app.query_one("#status")
        assert "yolo ON" in str(status.render())

        # /permissions reports the override.
        prompt.text = "/permissions"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        notices = list(app.query(SysMsg))
        assert "YOLO session override ON" in notices[-1].message_text

        # Toggle OFF restores the configured mode.
        prompt.text = "/yolo"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        assert app.yolo is False
        assert app._agent_config().approval_mode == base_mode

        # Session boundaries clear it: /new.
        prompt.text = "/yolo"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        assert app.yolo is True
        prompt.text = "/new"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        assert app.yolo is False

        # ...and /load.
        prompt.text = "/yolo"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        assert app.yolo is True
        prompt.text = "/load 1"
        prompt.post_message(Prompt.Submit())
        await pilot.pause()
        assert app.yolo is False
