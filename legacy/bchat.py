#!/usr/bin/env python3
"""bchat: full terminal chat UI for a local Basalt (OpenAI-style streaming) server.

LEGACY BASELINE — not part of the harness.  This single-file prototype was
migrated into ``ui/`` + ``app/`` in build step 1 (spec §16 Phase 1) and is
kept here only as the behavioural baseline the migrated UI must preserve
(review #41).  It is not imported by the application, tests, or packaging;
do not extend it.
"""
import json, os, re, shutil, socket, subprocess, threading, time, urllib.request
from datetime import datetime
from pathlib import Path

from rich.text import Text
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Collapsible, Footer, Markdown, Static, TextArea

BASE = os.environ.get("BCHAT_URL", "http://127.0.0.1:8080")
DATA = Path.home() / ".local/share/bchat"
DATA.mkdir(parents=True, exist_ok=True)
LAST = DATA / "last.json"
CTX = int(os.environ.get("BCHAT_CTX", "131072"))

HELP = """Keys: Enter send | Ctrl+J newline | Esc stop | Ctrl+T fold/unfold all thinking | Ctrl+R retry
Ctrl+Y copy reply | Ctrl+K copy code block (press again for earlier ones) | Ctrl+N new chat
PgUp/PgDn scroll | Up/Down (in prompt) recall earlier prompts | Ctrl+Q quit
Click a "thinking" bar to fold or unfold it. Hold Shift while dragging to select text with the mouse.
Commands: /new  /load [n]  /export  /system <text>  /temp <0-2|off>  /collapse  /model <name>  /help"""


class UserMsg(Static):
    def __init__(self, text: str):
        super().__init__(Text(text), classes="user")


class SysMsg(Static):
    def __init__(self, text: str):
        super().__init__(Text(text), classes="sys")


class AssistantMsg(Vertical):
    def __init__(self, data: dict | None = None):
        super().__init__(classes="assistant")
        d = data or {}
        self.loaded = data is not None
        self.thinking = d.get("thinking", "")
        self.answer = d.get("content", "")
        self.meta_text = d.get("meta", "")
        self.think_secs = d.get("think_secs", 0.0)
        self.t0 = time.time()
        self.think_end = None
        self.err = ""
        self.autocollapse = True
        self._tl = -1
        self._al = -1
        self._folded_once = False

    def compose(self) -> ComposeResult:
        with Collapsible(title="💭 thinking…", collapsed=False, classes="think"):
            yield Static("", classes="think-body")
        yield Markdown("", classes="ans")
        yield Static("", classes="meta")

    async def on_mount(self) -> None:
        if self.loaded:
            self.autocollapse = False
            self.query_one(Collapsible).collapsed = True
            await self.render_now(final=True)

    def think_title(self) -> str:
        if self.loaded:
            return f"💭 thought for {self.think_secs:.1f}s"
        s = (self.think_end or time.time()) - self.t0
        return f"💭 thought for {s:.1f}s" if self.think_end else f"💭 thinking… {s:.1f}s"

    async def render_now(self, final: bool = False) -> None:
        col = self.query_one(Collapsible)
        if self.thinking:
            col.display = True
            if len(self.thinking) != self._tl or final:
                self._tl = len(self.thinking)
                self.query_one(".think-body", Static).update(Text(self.thinking.strip()))
            col.title = self.think_title()
            if self.answer and self.autocollapse and not self._folded_once:
                col.collapsed = True
                self._folded_once = True
        if len(self.answer) != self._al or final:
            self._al = len(self.answer)
            await self.query_one(".ans", Markdown).update(self.answer)
        text = self.meta_text + (("  ⚠ " + self.err) if self.err else "")
        meta = self.query_one(".meta", Static)
        meta.display = bool(text)
        if text:
            meta.update(Text(text))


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
            event.stop(); event.prevent_default()
            self.post_message(self.Submit())
            return
        if k in ("ctrl+j", "shift+enter", "alt+enter"):
            event.stop(); event.prevent_default()
            self.insert("\n")
            return
        if k == "up" and self.cursor_location[0] == 0 and self.hist:
            event.stop(); event.prevent_default()
            self.hi = len(self.hist) - 1 if self.hi is None else max(0, self.hi - 1)
            self._show(self.hist[self.hi])
            return
        if k == "down" and self.hi is not None and self.cursor_location[0] >= self.document.line_count - 1:
            event.stop(); event.prevent_default()
            self.hi += 1
            if self.hi >= len(self.hist):
                self.hi = None
                self._show("")
            else:
                self._show(self.hist[self.hi])
            return
        await super()._on_key(event)


class BChat(App):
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

    def __init__(self):
        super().__init__()
        self.history: list[dict] = []
        self.system = ""
        self.temp: float | None = None
        self.model = "qwen4-35b-a3b"
        self.autocollapse = True
        self.generating = False
        self.active: AssistantMsg | None = None
        self.online: bool | None = None
        self.ctx_used = 0
        self.last_tps = 0.0
        self._stop = threading.Event()
        self._resp = None
        self._ci = 0

    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="chat")
        yield Static("", id="status")
        yield Prompt(id="prompt", soft_wrap=True, show_line_numbers=False)
        yield Footer()

    async def on_mount(self) -> None:
        self.set_interval(0.12, self.tick)
        self.query_one(Prompt).focus()
        if LAST.exists():
            try:
                await self.restore(json.loads(LAST.read_text()))
            except Exception:
                pass
        self.set_status()
        self.probe()

    # ---------- status / server ----------
    def set_status(self) -> None:
        used = self.ctx_used or sum(len(h["content"]) for h in self.history) // 4
        dot = "●" if self.online else ("○" if self.online is False else "…")
        state = "online" if self.online else ("OFFLINE" if self.online is False else "connecting")
        parts = [f"{dot} {state}", self.model, f"ctx {'' if self.ctx_used else '~'}{used}/{CTX}"]
        if self.last_tps:
            parts.append(f"{self.last_tps:.0f} t/s")
        if self.temp is not None:
            parts.append(f"temp {self.temp}")
        if self.system:
            parts.append("system prompt on")
        parts.append("auto-fold on" if self.autocollapse else "auto-fold off")
        self.query_one("#status", Static).update(Text("  ·  ".join(parts)))

    @work(thread=True, group="probe")
    def probe(self) -> None:
        try:
            with urllib.request.urlopen(BASE + "/v1/models", timeout=3) as r:
                ids = [m["id"] for m in json.load(r).get("data", [])]
            self.call_from_thread(self.set_online, True, ids)
        except Exception:
            self.call_from_thread(self.set_online, False, [])

    def set_online(self, ok: bool, ids: list) -> None:
        self.online = ok
        if ids and self.model not in ids:
            self.model = ids[0]
        self.set_status()

    # ---------- persistence ----------
    def save(self) -> None:
        LAST.write_text(json.dumps({"history": self.history, "system": self.system,
                                    "temp": self.temp, "model": self.model}))

    async def restore(self, data: dict) -> None:
        self.history = data.get("history", [])
        self.system = data.get("system", "")
        self.temp = data.get("temp")
        self.model = data.get("model", self.model)
        chat = self.query_one("#chat")
        await chat.remove_children()
        ws = [UserMsg(h["content"]) if h["role"] == "user" else AssistantMsg(h) for h in self.history]
        if ws:
            await chat.mount_all(ws)
        self.call_after_refresh(chat.scroll_end, animate=False)

    def archive(self) -> None:
        if self.history:
            self.save()
            shutil.copy(LAST, DATA / (datetime.now().strftime("%Y%m%d-%H%M%S") + ".json"))

    def sessions(self) -> list[Path]:
        return sorted(DATA.glob("2*.json"), reverse=True)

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
        self.history.append({"role": "user", "content": text})
        await self.query_one("#chat").mount(UserMsg(text))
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
            await self.say("System prompt set." if arg else "System prompt cleared.")
        elif cmd == "temp":
            try:
                self.temp = None if arg in ("", "off") else float(arg)
                await self.say(f"Temperature: {self.temp if self.temp is not None else 'server default'}")
            except ValueError:
                await self.say("Usage: /temp 0.7  or  /temp off")
        elif cmd == "collapse":
            self.autocollapse = not self.autocollapse
            await self.say(f"Auto-fold thinking once the answer starts: {'on' if self.autocollapse else 'off'}")
        elif cmd == "model":
            if arg:
                self.model = arg
            await self.say(f"Model: {self.model}")
        elif cmd == "export":
            path = Path.home() / f"bchat-{datetime.now():%Y%m%d-%H%M%S}.md"
            out = []
            for h in self.history:
                if h["role"] == "user":
                    out.append(f"## You\n\n{h['content']}\n")
                else:
                    if h.get("thinking"):
                        out.append(f"<details><summary>thinking</summary>\n\n{h['thinking'].strip()}\n\n</details>\n")
                    out.append(f"## Assistant\n\n{h['content']}\n")
            path.write_text("\n".join(out))
            await self.say(f"Exported to {path}")
        elif cmd == "load":
            files = self.sessions()
            if not arg.isdigit() or not (1 <= int(arg) <= len(files)):
                lines = []
                for i, f in enumerate(files[:15], 1):
                    try:
                        first = next((h["content"] for h in json.loads(f.read_text())["history"] if h["role"] == "user"), "")
                    except Exception:
                        first = "?"
                    lines.append(f"{i}. {f.stem}  {first[:60]!r}")
                await self.say("Saved chats (use /load N):\n" + ("\n".join(lines) or "none yet"))
                return
            self.archive()
            await self.restore(json.loads(files[int(arg) - 1].read_text()))
            self.save()
            self.set_status()
        else:
            await self.say("Unknown command. /help lists them.")
        self.set_status()

    # ---------- generation ----------
    async def begin_generation(self) -> None:
        chat = self.query_one("#chat")
        msg = AssistantMsg()
        msg.autocollapse = self.autocollapse
        await chat.mount(msg)
        self.call_after_refresh(chat.scroll_end, animate=False)
        self.active = msg
        self.generating = True
        self._ci = 0
        self._stop = threading.Event()
        self.generate(msg, self._stop)

    def api_messages(self) -> list[dict]:
        m = [{"role": "system", "content": self.system}] if self.system else []
        return m + [{"role": h["role"], "content": h["content"]} for h in self.history]

    @work(thread=True, exclusive=True, group="gen")
    def generate(self, msg: AssistantMsg, stop: threading.Event) -> None:
        payload = {"model": self.model, "messages": self.api_messages(), "stream": True}
        if self.temp is not None:
            payload["temperature"] = self.temp
        req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
        n, first, info = 0, None, {}
        try:
            self._resp = urllib.request.urlopen(req, timeout=900)
            for raw in self._resp:
                if stop.is_set():
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                s = line[5:].strip()
                if s == "[DONE]":
                    break
                try:
                    d = json.loads(s)
                except ValueError:
                    continue
                for key in ("usage", "timings"):
                    if d.get(key):
                        info[key] = d[key]
                ch = d.get("choices") or []
                if not ch:
                    continue
                delta = ch[0].get("delta") or {}
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c = delta.get("content") or ""
                if r:
                    msg.thinking += r
                if c:
                    if msg.think_end is None:
                        msg.think_end = time.time()
                    msg.answer += c
                if r or c:
                    n += 1
                    first = first or time.time()
        except Exception as e:
            if not stop.is_set():
                msg.err = f"{type(e).__name__}: {e}"
        try:
            self.call_from_thread(self.finish, msg, n, first, info, stop.is_set())
        except Exception:
            pass

    async def finish(self, msg: AssistantMsg, n: int, first, info: dict, stopped: bool) -> None:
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
        await msg.render_now(final=True)
        self.active = None
        self.generating = False
        chat = self.query_one("#chat")
        if not msg.answer.strip():
            # nothing usable came back: roll the turn back and give the text to the user again
            last = self.history.pop() if self.history and self.history[-1]["role"] == "user" else None
            users = list(chat.query(UserMsg))
            await msg.remove()
            if users and last:
                await users[-1].remove()
            if last:
                p = self.query_one(Prompt)
                p.text = last["content"]
                p.move_cursor(p.document.end)
            self.notify(msg.err or "Stopped before any answer. Your prompt is back in the box.",
                        severity="error" if msg.err else "warning")
            self.probe()
        else:
            self.history.append({"role": "assistant", "content": msg.answer, "thinking": msg.thinking,
                                 "meta": msg.meta_text, "think_secs": msg.think_secs})
            self.save()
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

    # ---------- actions ----------
    def action_stop(self) -> None:
        if not self.generating:
            return
        self._stop.set()
        try:
            self._resp.fp.raw._sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            try:
                self._resp.close()
            except Exception:
                pass

    def action_toggle_think(self) -> None:
        cols = list(self.query("AssistantMsg Collapsible").results(Collapsible))
        cols = [c for c in cols if c.display]
        if not cols:
            return
        fold = any(not c.collapsed for c in cols)
        for c in cols:
            c.collapsed = fold

    async def action_regen(self) -> None:
        if self.generating or not self.history or self.history[-1]["role"] != "assistant":
            return
        self.history.pop()
        msgs = list(self.query_one("#chat").query(AssistantMsg))
        if msgs:
            await msgs[-1].remove()
        await self.begin_generation()

    async def action_new(self) -> None:
        if self.generating:
            return
        self.archive()
        self.history, self.ctx_used, self.last_tps = [], 0, 0.0
        await self.query_one("#chat").remove_children()
        self.save()
        self.set_status()

    def last_answer(self) -> str:
        return next((h["content"] for h in reversed(self.history) if h["role"] == "assistant"), "")

    def copy(self, text: str, what: str) -> None:
        if not text:
            self.notify("Nothing to copy.", severity="warning")
            return
        for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "-ib"]):
            if shutil.which(cmd[0]):
                try:
                    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    p.stdin.write(text.encode()); p.stdin.close()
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


if __name__ == "__main__":
    BChat().run()
