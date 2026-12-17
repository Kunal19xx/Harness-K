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
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.message import Message
from textual.widgets import Footer, Static, TextArea

from app.application import Application
from app.events import StatusEvent
from errors import ModelUnavailable, StorageError
from model.client import list_models, stream_chat_completion
from model.schemas import ChatMessage, ModelEventKind
from storage.sessions import Session
from ui.messages import AssistantMsg, SysMsg, UserMsg
from ui.status import format_status

HELP = """Keys: Enter send | Ctrl+J newline | Esc stop | Ctrl+T fold/unfold all thinking | Ctrl+R retry
Ctrl+Y copy reply | Ctrl+K copy code block (press again for earlier ones) | Ctrl+N new chat
PgUp/PgDn scroll | Up/Down (in prompt) recall earlier prompts | Ctrl+Q quit
Click a "thinking" bar to fold or unfold it. Hold Shift while dragging to select text with the mouse.
Commands: /new  /load [n]  /export  /system <text>  /temp <0-2|off>  /collapse  /model <name>  /help"""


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
    TITLE = "bchat"
    CSS = """
    #chat { padding: 0 2; }
    UserMsg { margin: 1 0 0 0; padding: 0 1; border-left: thick $accent; background: $boost; }
    SysMsg { margin: 1 0 0 0; padding: 0 1; color: $text-muted; border-left: thick $warning; }
    AssistantMsg { margin: 1 0 0 0; height: auto; border-left: thick $success; padding-left: 1; }
    AssistantMsg .think { display: none; margin: 0 0 1 0; }
    AssistantMsg .think-body { color: $text-muted; text-style: italic; }
    AssistantMsg Markdown { margin: 0; padding: 0; }
    AssistantMsg .meta { display: none; color: $text-muted; height: auto; }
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
        cfg = host.services.config.model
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

    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="chat")
        yield Static("", id="status")
        yield Prompt(id="prompt", soft_wrap=True, show_line_numbers=False)
        yield Footer()

    async def on_mount(self) -> None:
        self.set_interval(0.12, self.tick)
        self.query_one(Prompt).focus()
        await self._restore_last_session()
        for issue in self.host.warnings:
            self.notify(
                f"{issue.field}: {issue.message}",
                severity="warning" if issue.severity == "warning" else "error",
                timeout=8,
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
        elif cmd == "export":
            await self._export()
        elif cmd == "load":
            await self._load(arg)
        else:
            await self.say("Unknown command. /help lists them.")
        self.set_status()

    async def _export(self) -> None:
        path = Path.home() / f"bchat-{datetime.now():%Y%m%d-%H%M%S}.md"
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

    async def _run_generation(self, msg: AssistantMsg) -> None:
        stopped = False
        err = ""
        first: float | None = None
        n = 0
        usage: dict = {}
        timings: dict = {}
        try:
            async for ev in stream_chat_completion(
                self.api_messages(),
                model=self.model,
                temperature=self.temp,
                stop_event=self._stop,
            ):
                if ev.kind == ModelEventKind.CONTENT_DELTA:
                    if msg.think_end is None:
                        msg.think_end = time.time()
                    msg.answer += ev.text
                    n += 1
                    first = first or time.time()
                elif ev.kind == ModelEventKind.REASONING_DELTA:
                    msg.thinking += ev.text
                    n += 1
                    first = first or time.time()
                elif ev.kind == ModelEventKind.USAGE:
                    usage = ev.usage or {}
                elif ev.kind == ModelEventKind.TIMING:
                    timings = ev.timing or {}
                elif ev.kind == ModelEventKind.ERROR:
                    err = ev.error or "server error"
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
        await self.finish(msg, n, first, {"usage": usage, "timings": timings}, stopped, err)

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
        last = self.session.messages.pop()
        try:
            self.store.delete_message(last.id)
        except StorageError:
            pass
        msgs = list(self.query_one("#chat").query(AssistantMsg))
        if msgs:
            await msgs[-1].remove()
        await self.begin_generation()

    async def action_new(self) -> None:
        if self.generating or self.session is None:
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