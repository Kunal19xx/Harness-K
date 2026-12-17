"""Chat message widgets, migrated from the bchat.py baseline (spec §11).

Visible behavior is preserved: user messages, system notices, and
assistant messages with a foldable thinking section, markdown answer, and
meta line.
"""
from __future__ import annotations

import time

from rich.text import Text
from textual.containers import Vertical
from textual.widgets import Collapsible, Markdown, Static


class UserMsg(Static):
    def __init__(self, text: str):
        super().__init__(Text(text), classes="user")
        self.message_text = text


class SysMsg(Static):
    def __init__(self, text: str):
        super().__init__(Text(text), classes="sys")
        self.message_text = text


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