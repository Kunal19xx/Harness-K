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