"""Textual chat UI (spec §11), migrated from the bchat.py baseline.

Preserved visible behavior: streaming chat with thinking display and fold
controls, stop/retry/new chat/load/export/copy-reply/copy-code, model and
temperature selection, session persistence (now SQLite instead of
last.json), prompt recall, and the status line.

Changes from the baseline: generation runs on the asyncio loop through the
httpx model client (no worker threads), history is the canonical
``ChatMessage`` list persisted via ``SessionStore``, and endpoint probes
run as background tasks posting :class:`StatusEvent`s.
"""
from __future__ import annotations

import asyncio
import dataclasses
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.message import Message
from textual.widgets import Button, Footer, Static, TextArea

from agent.loop import AgentStep, ToolActivity, run_agent
from app.application import Application
from app.events import AgentActivityEvent, AgentStepEvent, StatusEvent
from errors import ModelUnavailable, StorageError
from model.client import list_models, stream_chat_completion
from model.schemas import ChatMessage, ModelEvent, ModelEventKind
from permissions.approval import ApprovalRequest, ApprovalResult, set_approval_handler
from permissions.policy import PermissionPolicy
from skills.discovery import discover_skills
from storage.sessions import Session
from ui.messages import AssistantMsg, SysMsg, ToolActivityMsg, UserMsg
from ui.status import format_status

HELP = """Keys: Enter send | Ctrl+J newline | Esc stop | Ctrl+T fold/unfold all thinking | Ctrl+R retry
Ctrl+Y copy reply | Ctrl+K copy code block (press again for earlier ones) | Ctrl+N new chat
PgUp/PgDn scroll | Up/Down (in prompt) recall earlier prompts | Ctrl+Q quit
Click a "thinking" bar to fold or unfold it. Hold Shift while dragging to select text with the mouse.
Commands: /new  /load [n]  /sessions del N  /rename <title>  /export  /system <text>  /temp <0-2|off>  /collapse  /model <name>  /agent  /chat  /tools  /skills [name]  /notes [add|edit|del|search]  /sandbox  /workspace  /permissions  /help"""


class ApprovalPrompt(Static):
    """Inline prompt showing the exact action awaiting approval (spec §6.12).

    The user approves or denies this one action; approval is never inferred
    from other actions.  Timeout (handled by the approval broker) denies.
    """

    class Decision(Message):
        def __init__(self, prompt: "ApprovalPrompt", approved: bool) -> None:
            self.prompt = prompt
            self.approved = approved
            super().__init__()

    def __init__(self, request: ApprovalRequest, **kw) -> None:
        self.request = request
        self.decision_future: asyncio.Future | None = None
        super().__init__(**kw)

    def compose(self) -> ComposeResult:
        yield Static(
            f"[b]Approval needed[/b]  {self.request.describe()}", id="approval-title"
        )
        if self.request.reason:
            yield Static(self.request.reason, id="approval-reason")
        if self.request.preview:
            # Step 4: display-only rendering of the expected change (e.g.
            # the unified diff for a file modification).  Markup is off so
            # diff text is shown verbatim.
            yield Static(self.request.preview, id="approval-preview", markup=False)
        with Horizontal(id="approval-buttons"):
            yield Button("Approve", id="approval-approve", variant="success")
            yield Button("Deny", id="approval-deny", variant="error")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.post_message(self.Decision(self, event.button.id == "approval-approve"))


class Prompt(TextArea):
    class Submit(Message):
        pass

    def __init__(self, **kw):
        super().__init__(**kw)
        self.hist: list[str] = []
        self.hi: int | None = None

    def remember(self, text: str) -> None:
        if text and (not self.hist or self.hist[-1] != text):
            self.hist.append(text)
        self.hi = None

    def _show(self, text: str) -> None:
        self.text = text
        self.move_cursor(self.document.end)

    async def _on_key(self, event: events.Key) -> None:
        k = event.key
        if k == "enter":
            event.stop()
            event.prevent_default()
            self.post_message(self.Submit())
            return
        if k in ("ctrl+j", "shift+enter", "alt+enter"):
            event.stop()
            event.prevent_default()
            self.insert("\n")
            return
        if k == "up" and self.cursor_location[0] == 0 and self.hist:
            event.stop()
            event.prevent_default()
            self.hi = len(self.hist) - 1 if self.hi is None else max(0, self.hi - 1)
            self._show(self.hist[self.hi])
            return
        if (
            k == "down"
            and self.hi is not None
            and self.cursor_location[0] >= self.document.line_count - 1
        ):
            event.stop()
            event.prevent_default()
            self.hi += 1
            if self.hi >= len(self.hist):
                self.hi = None
                self._show("")
            else:
                self._show(self.hist[self.hi])
            return
        await super()._on_key(event)


class ChatApp(App):
    TITLE = "local-agent"
    CSS = """
    #chat { padding: 0 2; }
    UserMsg { margin: 1 0 0 0; padding: 0 1; border-left: thick $accent; background: $boost; }
    SysMsg { margin: 1 0 0 0; padding: 0 1; color: $text-muted; border-left: thick $warning; }
    AssistantMsg { margin: 1 0 0 0; height: auto; border-left: thick $success; padding-left: 1; }
    AssistantMsg .think { display: none; margin: 0 0 1 0; }
    AssistantMsg .think-body { color: $text-muted; text-style: italic; }
    AssistantMsg Markdown { margin: 0; padding: 0; }
    AssistantMsg .meta { display: none; color: $text-muted; height: auto; }
    ToolActivityMsg { margin: 1 0 0 2; padding: 0 1; color: $text-muted; height: auto; }
    ApprovalPrompt { margin: 1 0 0 2; padding: 1 2; height: auto; border: thick $warning; background: $boost; }
    ApprovalPrompt #approval-title { height: auto; }
    ApprovalPrompt #approval-reason { height: auto; color: $text-muted; }
    ApprovalPrompt #approval-preview { height: auto; max-height: 16; overflow-y: auto; margin-top: 1; padding: 0 1; background: $panel; color: $text; }
    ApprovalPrompt #approval-buttons { height: auto; margin-top: 1; }
    ApprovalPrompt Button { margin-right: 2; }
    #status { height: 1; padding: 0 2; color: $text-muted; }
    Prompt { height: auto; min-height: 3; max-height: 12; margin: 0 1; border: round $accent; }
    """
    BINDINGS = [
        Binding("escape", "stop", "Stop", priority=True),
        Binding("ctrl+t", "toggle_think", "Fold thinking", priority=True),
        Binding("ctrl+r", "regen", "Retry", priority=True),
        Binding("ctrl+y", "copy_answer", "Copy reply", priority=True),
        Binding("ctrl+k", "copy_code", "Copy code", priority=True),
        Binding("ctrl+n", "new", "New chat", priority=True),
        Binding("pageup", "scroll_up_page", "", show=False, priority=True),
        Binding("pagedown", "scroll_down_page", "", show=False, priority=True),
    ]

    def __init__(self, host: Application):
        super().__init__()
        self.host = host
        self.store = host.services.store
        app_cfg = host.services.config
        cfg = app_cfg.model
        self.model = cfg.model
        self.temp: float | None = cfg.temperature
        self.system = ""
        self.autocollapse = True
        self.session: Session | None = None
        self.generating = False
        self.active: AssistantMsg | None = None
        self.online: bool | None = None
        self.ctx_used = 0
        self.last_tps = 0.0
        self._stop: asyncio.Event | None = None
        self._task: asyncio.Task | None = None
        self._probe_task: asyncio.Task | None = None
        self._ci = 0
        # Agent mode (spec §11): tools only when the mode is explicitly on.
        self.mode = "agent" if app_cfg.app.default_mode == "agent" else "chat"
        self.agent_cfg = app_cfg.agent
        self.tools_cfg = app_cfg.tools
        self.workspace = app_cfg.workspace.default_root
        # Per-session skill selection (spec §11); toggled via /skills.
        self._enabled_skills: list[str] = []
        self.agent_step = 0
        self.agent_tool_calls = 0
        self._activities: dict[str, ToolActivityMsg] = {}
        # Sandbox capability + pending approvals (spec §6.12).
        self.sandbox_check = getattr(host.services, "sandbox_check", None)
        self._pending_approvals: dict[str, ApprovalPrompt] = {}

    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="chat")
        yield Static("", id="status")
        yield Prompt(id="prompt", soft_wrap=True, show_line_numbers=False)
        yield Footer()

    async def on_mount(self) -> None:
        self.set_interval(0.12, self.tick)
        self.query_one(Prompt).focus()
        # Register this UI as the approval handler (spec §6.12).  Only one
        # handler is active at a time; it is cleared on cleanup.
        set_approval_handler(self.handle_approval_request)
        await self._restore_last_session()
        for issue in self.host.warnings:
            self.notify(
                f"{issue.field}: {issue.message}",
                severity="warning" if issue.severity == "warning" else "error",
                timeout=8,
            )
        if self.sandbox_check is not None and not self.sandbox_check.ok:
            # Review #46: require_bwrap decides whether a missing sandbox is
            # an error (bwrap is required) or a warning.  Either way the
            # terminal tool fails closed per call — nothing runs on host.
            self.notify(
                "Sandbox unavailable: terminal commands are disabled "
                f"({self.sandbox_check.describe()}).",
                severity=(
                    "error"
                    if self.host.services.config.sandbox.require_bwrap
                    else "warning"
                ),
                timeout=10,
            )
        self.set_status()
        self._probe_task = asyncio.create_task(self._probe())

    # ---------- session / status ----------

    async def _restore_last_session(self) -> None:
        try:
            last_id = self.store.get_last_session_id()
        except StorageError:
            last_id = None
        session = None
        if last_id:
            try:
                session = self.store.load_session(last_id)
            except StorageError:
                session = None
        if session is None:
            session = self.store.create_session(model=self.model)
        self.session = session
        settings = session.settings
        self.system = str(settings.get("system", "") or "")
        temp = settings.get("temp")
        self.temp = float(temp) if isinstance(temp, (int, float)) and not isinstance(temp, bool) else None
        if session.model:
            self.model = session.model
        await self._render_session()

    async def _render_session(self) -> None:
        chat = self.query_one("#chat")
        await chat.remove_children()
        if self.session is None:
            return
        widgets = []
        for m in self.session.messages:
            if m.role == "user":
                widgets.append(UserMsg(m.content))
            elif m.role == "assistant":
                # A tool-call-only assistant message is not an answer; the
                # tool activity below shows what happened.  Rendering it
                # would produce a blank bubble.
                if not m.content.strip() and m.metadata.get("tool_calls"):
                    continue
                widgets.append(
                    AssistantMsg(
                        {
                            "content": m.content,
                            "thinking": str(m.metadata.get("thinking", "") or ""),
                            "meta": str(m.metadata.get("meta", "") or ""),
                            "think_secs": float(m.metadata.get("think_secs", 0.0) or 0.0),
                        }
                    )
                )
            elif m.role == "tool":
                # Replay tool activity for reloaded sessions (live turns get
                # the same widget via AgentActivityEvent).
                name = str(m.metadata.get("name", "tool"))
                ok = bool(m.metadata.get("ok", True))
                error = str(m.metadata.get("error_code", "") or "")
                activity = ToolActivityMsg(name, "")
                activity.update_status("ok" if ok else "error", error=error or None)
                widgets.append(activity)
        if widgets:
            await chat.mount_all(widgets)
        self.call_after_refresh(chat.scroll_end, animate=False)

    def _persist_settings(self) -> None:
        if self.session is None:
            return
        try:
            self.store.update_session_settings(
                self.session.id, {"system": self.system, "temp": self.temp}, model=self.model
            )
        except StorageError as exc:
            self.notify(exc.user_message, severity="warning")

    def set_status(self) -> None:
        total = self.host.services.config.app.max_context_tokens
        used = self.ctx_used
        approx = used == 0
        if not used and self.session is not None:
            used = sum(len(m.content) for m in self.session.messages) // 4
        self.query_one("#status", Static).update(
            format_status(
                online=self.online,
                model=self.model,
                ctx_used=used,
                ctx_total=total,
                ctx_approx=approx,
                last_tps=self.last_tps,
                temp=self.temp,
                has_system=bool(self.system),
                autocollapse=self.autocollapse,
                mode=self.mode,
                agent_counters=(self.agent_step, self.agent_tool_calls)
                if self.mode == "agent"
                else None,
                skills=self._enabled_skills or None,
                notes=self._note_count(),
            )
        )

    async def _probe(self) -> None:
        try:
            models = await list_models(timeout=3.0)
            self.post_message(StatusEvent(True, [m.id for m in models]))
        except Exception:
            self.post_message(StatusEvent(False))

    def on_status_event(self, event: StatusEvent) -> None:
        self.online = event.online
        if event.model_ids and self.model not in event.model_ids:
            self.model = event.model_ids[0]
        self.set_status()

    # ---------- input handling ----------

    async def on_prompt_submit(self, _: Prompt.Submit) -> None:
        p = self.query_one(Prompt)
        text = p.text.strip()
        if not text:
            return
        if self.generating:
            self.notify("Still generating. Esc to stop.", severity="warning")
            return
        p.remember(text)
        p.clear()
        if text.startswith("/"):
            await self.command(text)
            return
        if self.session is None:
            return
        msg = ChatMessage.create("user", text)
        self.session.messages.append(msg)
        try:
            self.store.save_message(self.session.id, msg)
        except StorageError as exc:
            self.session.messages.pop()
            self.notify(exc.user_message, severity="error")
            return
        await self.query_one("#chat").mount(UserMsg(text))
        self.call_after_refresh(self.query_one("#chat").scroll_end, animate=False)
        await self.begin_generation()

    async def say(self, text: str) -> None:
        chat = self.query_one("#chat")
        await chat.mount(SysMsg(text))
        self.call_after_refresh(chat.scroll_end, animate=False)

    async def command(self, text: str) -> None:
        cmd, _, arg = text[1:].partition(" ")
        arg = arg.strip()
        if cmd == "new":
            await self.action_new()
        elif cmd == "help":
            await self.say(HELP)
        elif cmd == "system":
            self.system = arg
            self._persist_settings()
            await self.say("System prompt set." if arg else "System prompt cleared.")
        elif cmd == "temp":
            try:
                self.temp = None if arg in ("", "off") else float(arg)
                self._persist_settings()
                await self.say(
                    f"Temperature: {self.temp if self.temp is not None else 'server default'}"
                )
            except ValueError:
                await self.say("Usage: /temp 0.7  or  /temp off")
        elif cmd == "collapse":
            self.autocollapse = not self.autocollapse
            await self.say(
                f"Auto-fold thinking once the answer starts: {'on' if self.autocollapse else 'off'}"
            )
        elif cmd == "model":
            if arg:
                self.model = arg
                self._persist_settings()
            await self.say(f"Model: {self.model}")
        elif cmd == "agent":
            self.mode = "agent"
            await self.say(
                "Agent mode on: workspace tools enabled. Sensitive actions "
                "(like running commands) ask for your approval first."
            )
        elif cmd == "chat":
            self.mode = "chat"
            await self.say("Chat mode on: plain conversation, no tools.")
        elif cmd == "tools":
            names = self._enabled_tool_names()
            await self.say("Enabled tools: " + (", ".join(names) if names else "none"))
        elif cmd == "skills":
            await self._skills_command(arg)
        elif cmd == "notes":
            await self._notes_command(arg)
        elif cmd == "rename":
            await self._rename_command(arg)
        elif cmd == "sessions":
            await self._sessions_command(arg)
        elif cmd == "sandbox":
            check = self.sandbox_check
            if check is None:
                await self.say("Sandbox: not probed yet.")
            elif check.ok:
                await self.say(f"Sandbox: ready ({check.describe()}).")
            else:
                await self.say(
                    f"Sandbox: unavailable ({check.describe()}). Terminal "
                    "commands are disabled; nothing falls back to the host."
                )
        elif cmd == "workspace":
            await self.say(f"Workspace root: {self.workspace}")
        elif cmd == "permissions":
            pol = self.host.services.config.permissions
            await self.say(
                f"Approval mode: {pol.approval_mode} · workspace reads: "
                f"{'allowed' if pol.allow_workspace_reads else 'denied'} · "
                f"writes need approval: {pol.ask_before_workspace_writes} · "
                f"commands need approval: {pol.ask_before_commands}"
            )
        elif cmd == "export":
            await self._export()
        elif cmd == "load":
            await self._load(arg)
        else:
            await self.say("Unknown command. /help lists them.")
        self.set_status()

    async def _skills_command(self, arg: str) -> None:
        """List discovered skills or toggle one's selection (spec §11).

        Selection is per app session and in-memory; skills never change
        permission policy or enable tools by themselves.
        """
        cfg = self.host.services.config.skills
        if not cfg.enabled:
            await self.say("Skills are disabled ([skills].enabled = false).")
            return
        discovered = discover_skills(cfg.roots)
        if not arg:
            if not discovered:
                await self.say("No skills found in the configured roots.")
                return
            lines = []
            for m in discovered:
                mark = "[x]" if m.name in self._enabled_skills else "[ ]"
                disabled = " (disabled in manifest)" if not m.enabled else ""
                lines.append(f"{mark} {m.name} v{m.version}{disabled} — {m.description}")
                if m.tags:
                    lines.append(f"      tags: {', '.join(m.tags)}")
                if m.tools:
                    lines.append(
                        f"      suggests tools: {', '.join(m.tools)} "
                        "(enable them via config; skills never grant tools)"
                    )
            await self.say(
                "Skills — /skills <name> toggles selection for agent runs:\n"
                + "\n".join(lines)
            )
            return
        manifest = next((m for m in discovered if m.name == arg), None)
        if manifest is None:
            await self.say(f"Unknown skill: {arg}")
            return
        if not manifest.enabled:
            await self.say(f"Skill '{arg}' is disabled in its manifest.")
            return
        if arg in self._enabled_skills:
            self._enabled_skills.remove(arg)
            await self.say(f"Skill deselected: {arg}")
        else:
            self._enabled_skills.append(arg)
            await self.say(
                f"Skill selected: {arg} — its instructions join the agent "
                "system prompt (below the safety policy; they cannot "
                "override it)."
            )

    async def _notes_command(self, arg: str) -> None:
        """User-managed memory notes (spec §6.14).

        Notes are created, edited, and deleted by the user only; agent
        runs retrieve relevant ones as bounded, untrusted context.  The
        agent never writes notes autonomously.
        """
        memory = self.host.services.memory
        cfg = self.host.services.config.tools
        if memory is None or not cfg.memory:
            await self.say("Memory is disabled ([tools].memory = false).")
            return
        sub, _, rest = arg.partition(" ")
        rest = rest.strip()
        try:
            if sub in ("", "list"):
                notes = memory.list_notes(limit=20)
                if not notes:
                    await self.say(
                        "No notes yet.  /notes add <title> | <content> creates one; "
                        "relevant notes join agent runs as untrusted context."
                    )
                    return
                lines = []
                for note in notes:
                    stamp = datetime.fromtimestamp(note.updated_at).strftime("%Y%m%d-%H%M%S")
                    tags = f"  [{', '.join(note.tags)}]" if note.tags else ""
                    lines.append(f"{note.id[:8]}  {stamp}  {note.title[:60]}{tags}")
                await self.say(
                    "Notes (newest first) — /notes add|edit|del|search:\n" + "\n".join(lines)
                )
            elif sub == "add":
                title, sep, content = rest.partition("|")
                note = memory.save_note(title.strip(), content.strip() if sep else "")
                await self.say(f"Note saved: {note.id[:8]}  {note.title}")
            elif sub == "edit":
                note_id, _, remainder = rest.partition("|")
                note_id = note_id.strip()
                target = self._find_note(memory, note_id)
                if target is None:
                    await self.say(f"Unknown note id: {note_id or '(empty)'}")
                    return
                if "|" in remainder:
                    new_title, _, new_content = remainder.partition("|")
                    updated = memory.update_note(
                        target.id, title=new_title.strip(), content=new_content.strip()
                    )
                else:
                    updated = memory.update_note(target.id, content=remainder.strip())
                await self.say(f"Note updated: {updated.id[:8]}  {updated.title}")
            elif sub == "del":
                target = self._find_note(memory, rest.strip())
                if target is None:
                    await self.say(f"Unknown note id: {rest.strip() or '(empty)'}")
                    return
                memory.delete_note(target.id)
                await self.say(f"Note deleted: {target.id[:8]}  {target.title}")
            elif sub == "search":
                from memory.retrieval import search_notes

                notes = search_notes(memory, rest, limit=5)
                if not notes:
                    await self.say("No notes match." if rest.strip() else "Usage: /notes search <query>")
                    return
                lines = []
                for note in notes:
                    excerpt = note.content.strip().replace("\n", " ")[:200]
                    lines.append(f"{note.id[:8]}  {note.title}  {excerpt}")
                await self.say("Matching notes:\n" + "\n".join(lines))
            else:
                await self.say("Usage: /notes [add <title> | <content> | edit <id> | ... | del <id> | search <query>]")
        except (ValueError, StorageError) as exc:
            await self.say(getattr(exc, "user_message", None) or str(exc))

    @staticmethod
    def _find_note(memory, id_prefix: str):
        """Resolve a note by full id or unique id prefix (as listed)."""
        if not id_prefix:
            return None
        matches = [n for n in memory.list_notes(limit=200) if n.id.startswith(id_prefix)]
        if len(matches) == 1:
            return matches[0]
        return None

    def _note_count(self) -> int | None:
        """Note count for the status bar: agent mode only, memory gated.

        ``COUNT(*)`` on a small user-managed table is cheap; chat mode
        never queries it (spec §4: idle/chat startup stays lightweight).
        """
        if self.mode != "agent":
            return None
        memory = self.host.services.memory
        if memory is None or not self.host.services.config.tools.memory:
            return None
        try:
            return memory.count_notes()
        except StorageError:
            return None

    async def _rename_command(self, arg: str) -> None:
        """Rename the current session (step 7 session management)."""
        if self.session is None:
            await self.say("No session to rename.")
            return
        if not arg:
            await self.say("Usage: /rename <title>")
            return
        try:
            self.store.rename_session(self.session.id, arg)
        except (ValueError, StorageError) as exc:
            await self.say(getattr(exc, "user_message", None) or str(exc))
            return
        await self.say(f"Session renamed: {arg}")

    async def _sessions_command(self, arg: str) -> None:
        """List saved sessions or delete one (step 7 session management).

        ``/sessions`` lists; ``/sessions del N`` deletes the Nth entry.
        Deleting the open session starts a fresh one — the history of
        every other session stays discoverable via /load.
        """
        sub, _, rest = arg.partition(" ")
        if sub and sub != "del":
            await self.say("Usage: /sessions  or  /sessions del N")
            return
        try:
            summaries = self.store.list_sessions(limit=15)
        except StorageError as exc:
            await self.say(exc.user_message)
            return
        if not sub:
            if not summaries:
                await self.say("No saved sessions yet.")
                return
            lines = []
            for i, s in enumerate(summaries, 1):
                stamp = datetime.fromtimestamp(s.updated_at).strftime("%Y%m%d-%H%M%S")
                current = " (open)" if self.session is not None and s.id == self.session.id else ""
                lines.append(f"{i}. {stamp}  {(s.title or '(untitled)')[:60]}  ({s.message_count} msgs){current}")
            await self.say("Saved sessions — /sessions del N deletes:\n" + "\n".join(lines))
            return
        if not rest.isdigit() or not (1 <= int(rest) <= len(summaries)):
            await self.say("Usage: /sessions del N  (N from /sessions)")
            return
        target = summaries[int(rest) - 1]
        try:
            self.store.delete_session(target.id)
        except StorageError as exc:
            await self.say(exc.user_message)
            return
        if self.session is not None and target.id == self.session.id:
            self.session = self.store.create_session(model=self.model)
            self.ctx_used, self.last_tps = 0, 0.0
            await self.query_one("#chat").remove_children()
            self._persist_settings()
        await self.say(f"Session deleted ({target.message_count} messages).")

    async def _export(self) -> None:
        path = Path.home() / f"local-agent-{datetime.now():%Y%m%d-%H%M%S}.md"
        out = []
        for m in self.session.messages if self.session else []:
            if m.role == "user":
                out.append(f"## You\n\n{m.content}\n")
            elif m.role == "assistant":
                thinking = str(m.metadata.get("thinking", "") or "")
                if thinking:
                    out.append(f"<details><summary>thinking</summary>\n\n{thinking.strip()}\n\n</details>\n")
                out.append(f"## Assistant\n\n{m.content}\n")
        path.write_text("\n".join(out))
        await self.say(f"Exported to {path}")

    async def _load(self, arg: str) -> None:
        # Review #36: /load must not swap the session mid-run (submit
        # already blocks while generating; /load did not).
        if self.generating:
            self.notify("Still generating. Esc to stop.", severity="warning")
            return
        try:
            summaries = self.store.list_sessions(limit=15)
        except StorageError as exc:
            await self.say(exc.user_message)
            return
        if not arg.isdigit() or not (1 <= int(arg) <= len(summaries)):
            lines = []
            for i, s in enumerate(summaries, 1):
                stamp = datetime.fromtimestamp(s.updated_at).strftime("%Y%m%d-%H%M%S")
                lines.append(f"{i}. {stamp}  {(s.title or '(untitled)')[:60]!r}  ({s.message_count} msgs)")
            await self.say("Saved chats (use /load N):\n" + ("\n".join(lines) or "none yet"))
            return
        target = summaries[int(arg) - 1]
        try:
            session = self.store.load_session(target.id)
        except StorageError as exc:
            await self.say(exc.user_message)
            return
        self.session = session
        settings = session.settings
        self.system = str(settings.get("system", "") or "")
        temp = settings.get("temp")
        self.temp = float(temp) if isinstance(temp, (int, float)) and not isinstance(temp, bool) else None
        if session.model:
            self.model = session.model
        self.ctx_used, self.last_tps = 0, 0.0
        await self._render_session()

    # ---------- generation ----------

    async def begin_generation(self) -> None:
        if self.mode == "agent":
            await self._begin_agent_generation()
            return
        chat = self.query_one("#chat")
        msg = AssistantMsg()
        msg.autocollapse = self.autocollapse
        await chat.mount(msg)
        self.call_after_refresh(chat.scroll_end, animate=False)
        self.active = msg
        self.generating = True
        self._stop = asyncio.Event()
        self._task = asyncio.create_task(self._run_generation(msg))

    def api_messages(self) -> list[ChatMessage]:
        msgs: list[ChatMessage] = []
        if self.system:
            msgs.append(ChatMessage.create("system", self.system))
        if self.session is not None:
            msgs.extend(self.session.messages)
        return msgs

    def _consume_model_event(self, msg: AssistantMsg, ev, state: dict) -> None:
        """Apply one model event to the active assistant message."""
        if ev.kind == ModelEventKind.CONTENT_DELTA:
            if msg.think_end is None:
                msg.think_end = time.time()
            msg.answer += ev.text
            state["n"] += 1
            state["first"] = state["first"] or time.time()
        elif ev.kind == ModelEventKind.REASONING_DELTA:
            msg.thinking += ev.text
            state["n"] += 1
            state["first"] = state["first"] or time.time()
        elif ev.kind == ModelEventKind.USAGE:
            state["usage"] = ev.usage or {}
        elif ev.kind == ModelEventKind.TIMING:
            state["timings"] = ev.timing or {}
        elif ev.kind == ModelEventKind.ERROR:
            state["error"] = ev.error or "server error"

    def _enabled_tool_names(self) -> list[str]:
        """Tool names enabled for agent mode, from the [tools] config.

        The terminal tool is only listed when ``[tools].terminal`` is on and
        the sandbox is available; otherwise it fails closed.  The step-4
        editing tools share the ``filesystem`` switch and route through the
        approval prompt (diff shown) in ask mode.  The step-6 HTTP tool and
        browser tools follow ``[tools].http`` / ``[tools].browser`` (both
        off by default); browser actions are high risk and always require
        approval in ask mode.
        """
        names: list[str] = []
        if self.tools_cfg.filesystem:
            names += [
                "read_file",
                "list_directory",
                "search_files",
                "write_file",
                "edit_file",
                "apply_patch",
            ]
        if self.tools_cfg.terminal:
            names.append("run_command")
        if self.tools_cfg.http:
            names.append("http_request")
        if self.tools_cfg.browser:
            names += [
                "browser_open",
                "browser_click",
                "browser_type",
                "browser_extract",
                "browser_close",
            ]
        return names

    async def handle_approval_request(self, request: ApprovalRequest) -> ApprovalResult:
        """Approval handler (spec §6.12): show the exact action and await an
        explicit decision.  The broker enforces the timeout; a cancelled run
        or a missing decision denies rather than approving.
        """
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        prompt = ApprovalPrompt(request)
        prompt.decision_future = future
        self._pending_approvals[request.request_id] = prompt
        chat = self.query_one("#chat")
        await chat.mount(prompt)
        self.call_after_refresh(chat.scroll_end, animate=False)
        try:
            approved = await future
        except asyncio.CancelledError:
            approved = False
            raise
        finally:
            self._pending_approvals.pop(request.request_id, None)
            try:
                await prompt.remove()
            except Exception:  # noqa: BLE001 — widget may already be gone
                pass
        return ApprovalResult(
            approved=bool(approved),
            reason="approved by user" if approved else "denied by user",
        )

    def on_approval_prompt_decision(self, event: ApprovalPrompt.Decision) -> None:
        future = event.prompt.decision_future
        if future is not None and not future.done():
            future.set_result(event.approved)

    def _agent_config(self):
        # Review #47: build a per-run copy instead of mutating the shared
        # AgentConfig held by the application services (the UI must not
        # leak this turn's tool/skill selection into the next reader).
        return dataclasses.replace(
            self.agent_cfg,
            enabled_tools=self._enabled_tool_names(),
            enabled_skills=list(self._enabled_skills),
        )

    async def _begin_agent_generation(self) -> None:
        chat = self.query_one("#chat")
        msg = AssistantMsg()
        msg.autocollapse = self.autocollapse
        await chat.mount(msg)
        self.call_after_refresh(chat.scroll_end, animate=False)
        self.active = msg
        self.generating = True
        self._stop = asyncio.Event()
        self.agent_step = 0
        self.agent_tool_calls = 0
        self._activities = {}
        self._task = asyncio.create_task(self._run_agent_generation(msg))

    async def _run_agent_generation(self, msg: AssistantMsg) -> None:
        session = self.session
        if session is None:
            self.generating = False
            return
        user_text = next(
            (m.content for m in reversed(session.messages) if m.role == "user"), ""
        )
        pre_count = len(session.messages)
        try:
            self.workspace.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass  # tools report path errors if the root is unusable
        config = self.host.services.config
        policy = PermissionPolicy.from_config(
            config.permissions, tool_names=self._enabled_tool_names()
        )
        state: dict = {"n": 0, "first": None, "usage": {}, "timings": {}}

        def emit(event) -> None:
            if isinstance(event, ModelEvent):
                self._consume_model_event(msg, event, state)
            elif isinstance(event, ToolActivity):
                self.post_message(AgentActivityEvent(event))
            elif isinstance(event, AgentStep):
                self.post_message(AgentStepEvent(event.step, event.tool_calls))

        result = None
        try:
            result = await run_agent(
                session,
                user_text,
                self._agent_config(),
                emit,
                self._stop,
                policy=policy,
                workspace=self.workspace,
                sandbox_config=config.sandbox,
                skill_roots=config.skills.roots if config.skills.enabled else None,
                skill_auto_select=config.skills.auto_select,
                tools_config=config.tools,
                memory_store=self.host.services.memory,
                sandbox_check=self.sandbox_check,
            )
        except asyncio.CancelledError:
            result = None
        await self._finish_agent_turn(msg, result, pre_count, state)

    async def _finish_agent_turn(
        self, msg: AssistantMsg, result, pre_count: int, state: dict
    ) -> None:
        session = self.session
        chat = self.query_one("#chat")
        stopped = result is None or result.status == "cancelled"
        err = "" if result is None else (result.error or "")
        # Persist everything the loop appended (assistant/tool messages).
        if session is not None:
            for m in session.messages[pre_count:]:
                try:
                    self.store.save_message(session.id, m)
                except StorageError as exc:
                    self.notify(exc.user_message, severity="error")
        end = time.time()
        if msg.think_end is None:
            msg.think_end = end
        msg.think_secs = msg.think_end - msg.t0
        us = state.get("usage") or {}
        toks = us.get("completion_tokens") or (len(msg.answer) // 4)
        msg.meta_text = (
            f"{toks} tok · step {self.agent_step} · {self.agent_tool_calls} tool calls · "
            f"{end - msg.t0:.1f}s"
        ) + ("  · stopped" if stopped else "")
        if err:
            msg.err = err
        await msg.render_now(final=True)
        self.active = None
        self.generating = False
        if not msg.answer.strip():
            # Nothing usable came back: roll the whole turn back and give
            # the user their prompt back (baseline behavior).
            last_user = None
            if session is not None:
                for m in reversed(session.messages[pre_count:]):
                    try:
                        self.store.delete_message(m.id)
                    except StorageError:
                        pass
                del session.messages[pre_count:]
                if session.messages and session.messages[-1].role == "user":
                    last_user = session.messages.pop()
                    try:
                        self.store.delete_message(last_user.id)
                    except StorageError:
                        pass
            for widget in list(self._activities.values()):
                await widget.remove()
            self._activities = {}
            await msg.remove()
            users = list(chat.query(UserMsg))
            if users and last_user:
                await users[-1].remove()
            if last_user:
                p = self.query_one(Prompt)
                p.text = last_user.content
                p.move_cursor(p.document.end)
            self.notify(
                err or "Stopped before any answer. Your prompt is back in the box.",
                severity="error" if err else "warning",
            )
            self._probe_task = asyncio.create_task(self._probe())
        self.set_status()
        self.query_one(Prompt).focus()

    async def on_agent_activity_event(self, event: AgentActivityEvent) -> None:
        act = event.activity
        widget = self._activities.get(act.tool_call_id)
        chat = self.query_one("#chat")
        if widget is None:
            widget = ToolActivityMsg(act.name, act.arguments_preview)
            self._activities[act.tool_call_id] = widget
            await chat.mount(widget)
            self.call_after_refresh(chat.scroll_end, animate=False)
        else:
            widget.update_status(act.status, act.elapsed_seconds, act.error)

    def on_agent_step_event(self, event: AgentStepEvent) -> None:
        self.agent_step = event.step
        self.agent_tool_calls = event.tool_calls
        self.set_status()

    async def _run_generation(self, msg: AssistantMsg) -> None:
        stopped = False
        err = ""
        state: dict = {"n": 0, "first": None, "usage": {}, "timings": {}}
        try:
            async for ev in stream_chat_completion(
                self.api_messages(),
                model=self.model,
                temperature=self.temp,
                stop_event=self._stop,
            ):
                self._consume_model_event(msg, ev, state)
                if state.get("error"):
                    err = state["error"]
                    break
        except asyncio.CancelledError:
            stopped = True
        except ModelUnavailable as exc:
            if self._stop is None or not self._stop.is_set():
                err = exc.user_message
        except Exception as exc:
            if self._stop is None or not self._stop.is_set():
                err = f"{type(exc).__name__}: {exc}"
        else:
            stopped = self._stop is not None and self._stop.is_set()
        await self.finish(
            msg,
            state["n"],
            state["first"],
            {"usage": state["usage"], "timings": state["timings"]},
            stopped,
            err,
        )

    async def finish(self, msg: AssistantMsg, n: int, first, info: dict, stopped: bool, err: str = "") -> None:
        end = time.time()
        if msg.think_end is None:
            msg.think_end = end
        msg.think_secs = msg.think_end - msg.t0
        tm, us = info.get("timings") or {}, info.get("usage") or {}
        tps = tm.get("predicted_per_second") or ((n / (end - first)) if first and end > first else 0)
        if us.get("prompt_tokens"):
            self.ctx_used = us["prompt_tokens"] + us.get("completion_tokens", 0)
        else:
            self.ctx_used = 0
        if tps:
            self.last_tps = float(tps)
        toks = us.get("completion_tokens") or n
        msg.meta_text = f"{toks} tok · {end - msg.t0:.1f}s · {tps:.0f} t/s" + ("  · stopped" if stopped else "")
        if err:
            msg.err = err
        await msg.render_now(final=True)
        self.active = None
        self.generating = False
        chat = self.query_one("#chat")
        if not msg.answer.strip():
            # Nothing usable came back: roll the turn back and give the text
            # to the user again (baseline behavior).
            last = None
            if self.session is not None and self.session.messages and self.session.messages[-1].role == "user":
                last = self.session.messages.pop()
                try:
                    self.store.delete_message(last.id)
                except StorageError:
                    pass
            users = list(chat.query(UserMsg))
            await msg.remove()
            if users and last:
                await users[-1].remove()
            if last:
                p = self.query_one(Prompt)
                p.text = last.content
                p.move_cursor(p.document.end)
            problem = err or msg.err
            self.notify(
                problem or "Stopped before any answer. Your prompt is back in the box.",
                severity="error" if problem else "warning",
            )
            self._probe_task = asyncio.create_task(self._probe())
        else:
            if self.session is not None:
                assistant_msg = ChatMessage.create(
                    "assistant",
                    msg.answer,
                    metadata={
                        "thinking": msg.thinking,
                        "meta": msg.meta_text,
                        "think_secs": msg.think_secs,
                    },
                )
                self.session.messages.append(assistant_msg)
                try:
                    self.store.save_message(self.session.id, assistant_msg)
                except StorageError as exc:
                    self.notify(exc.user_message, severity="error")
        self.set_status()
        self.query_one(Prompt).focus()

    async def tick(self) -> None:
        m = self.active
        if m is None:
            return
        chat = self.query_one("#chat")
        follow = chat.max_scroll_y - chat.scroll_y < 4
        await m.render_now()
        if follow:
            self.call_after_refresh(chat.scroll_end, animate=False)

    # ---------- lifecycle ----------

    async def cleanup(self) -> None:
        """Cancel background tasks (called by shutdown_application)."""
        set_approval_handler(None)
        # Deny any approval still pending so nothing hangs on shutdown.
        for prompt in list(self._pending_approvals.values()):
            fut = prompt.decision_future
            if fut is not None and not fut.done():
                fut.set_result(False)
        self._pending_approvals.clear()
        tasks = [t for t in (self._task, self._probe_task) if t is not None and not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    # ---------- actions ----------

    def action_stop(self) -> None:
        if not self.generating:
            return
        if self._stop is not None:
            self._stop.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()

    def action_toggle_think(self) -> None:
        from textual.widgets import Collapsible

        cols = list(self.query("AssistantMsg Collapsible").results(Collapsible))
        cols = [c for c in cols if c.display]
        if not cols:
            return
        fold = any(not c.collapsed for c in cols)
        for c in cols:
            c.collapsed = fold

    async def action_regen(self) -> None:
        if (
            self.generating
            or self.session is None
            or not self.session.messages
            or self.session.messages[-1].role != "assistant"
        ):
            return
        # Review #35: remove the *entire* last turn — every message after the
        # last user message — not just the final assistant bubble.  Popping
        # only the answer orphans the tool activity (and any intermediate
        # assistant tool-call message) in both the persisted history and the
        # on-screen transcript.  The user message itself is kept so the model
        # regenerates an answer to the same prompt.
        while self.session.messages and self.session.messages[-1].role != "user":
            stale = self.session.messages.pop()
            try:
                self.store.delete_message(stale.id)
            except StorageError:
                pass
        # Re-render so the transcript matches the cleaned history (this also
        # drops the stale tool-activity widgets).
        await self._render_session()
        await self.begin_generation()

    async def action_new(self) -> None:
        if self.generating:
            self.notify("Still generating. Esc to stop.", severity="warning")
            return
        if self.session is None:
            return
        # The old session stays persisted in SQLite (discoverable via /load).
        self.session = self.store.create_session(model=self.model)
        self.ctx_used, self.last_tps = 0, 0.0
        await self.query_one("#chat").remove_children()
        self._persist_settings()
        self.set_status()

    def last_answer(self) -> str:
        if self.session is None:
            return ""
        return next((m.content for m in reversed(self.session.messages) if m.role == "assistant"), "")

    def copy(self, text: str, what: str) -> None:
        if not text:
            self.notify("Nothing to copy.", severity="warning")
            return
        for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "-ib"]):
            if shutil.which(cmd[0]):
                try:
                    p = subprocess.Popen(
                        cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    )
                    p.stdin.write(text.encode())
                    p.stdin.close()
                    break
                except Exception:
                    continue
        self.copy_to_clipboard(text)  # terminal clipboard (OSC 52) as well
        self.notify(f"Copied {what}.")

    def action_copy_answer(self) -> None:
        self.copy(self.last_answer(), "reply")

    def action_copy_code(self) -> None:
        blocks = re.findall(r"```[^\n]*\n(.*?)```", self.last_answer(), re.S)
        if not blocks:
            self.notify("No code block in the last reply.", severity="warning")
            return
        i = self._ci % len(blocks)
        self._ci += 1
        self.copy(blocks[-1 - i], f"code block {i + 1}/{len(blocks)} (from the end)")

    def action_scroll_up_page(self) -> None:
        self.query_one("#chat").scroll_page_up(animate=False)

    def action_scroll_down_page(self) -> None:
        self.query_one("#chat").scroll_page_down(animate=False)