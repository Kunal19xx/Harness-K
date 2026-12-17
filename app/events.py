"""Application-level Textual events (spec §3, app/events.py)."""
from __future__ import annotations

from textual.message import Message


class StatusEvent(Message):
    """Posted by background tasks when endpoint/model state changes.

    Keeps probe/health work off the UI render path: background tasks post
    this event; the app handles it and refreshes the status line.
    """

    def __init__(self, online: bool | None, model_ids: list[str] | None = None) -> None:
        self.online = online
        self.model_ids = model_ids or []
        super().__init__()


class AgentActivityEvent(Message):
    """Posted by the agent loop's emit callback for one tool call."""

    def __init__(self, activity) -> None:
        # agent.loop.ToolActivity (duck-typed to avoid an import cycle).
        self.activity = activity
        super().__init__()


class AgentStepEvent(Message):
    """Posted by the agent loop's emit callback with loop counters."""

    def __init__(self, step: int, tool_calls: int) -> None:
        self.step = step
        self.tool_calls = tool_calls
        super().__init__()