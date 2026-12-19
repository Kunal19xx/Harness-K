"""Session persistence (spec §6.13).

Documented deviation: spec §6.13 lists free functions; to avoid global
mutable state (spec §17 rule 7) they are implemented as methods on
:class:`SessionStore`, bound to a :class:`~storage.database.Database`.
Method names and semantics match the spec.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field

from errors import StorageError
from model.schemas import ROLES, ChatMessage
from storage.database import Database


@dataclass(frozen=True, slots=True)
class SessionSummary:
    """Compact session metadata for the UI (no message bodies)."""

    id: str
    title: str | None
    created_at: float
    updated_at: float
    model: str | None
    message_count: int


@dataclass(slots=True)
class Session:
    """One conversation session with its ordered messages."""

    id: str
    title: str | None
    created_at: float
    updated_at: float
    model: str | None
    system_prompt_id: str | None
    settings_json: str
    messages: list[ChatMessage] = field(default_factory=list)
    # P-02 (prompt-cache hysteresis): index into ``messages`` where the
    # previous model request's compaction window started.  A projection
    # cursor only — never persisted, never part of the history.  Resets
    # to 0 when the session is reloaded from the database.
    compaction_front: int = 0

    @property
    def settings(self) -> dict:
        try:
            data = json.loads(self.settings_json)
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}


class SessionStore:
    def __init__(self, db: Database) -> None:
        self._db = db

    # ---- sessions ----

    def create_session(self, title: str | None = None, model: str | None = None) -> Session:
        session_id = uuid.uuid4().hex
        now = time.time()
        self._db.execute(
            "INSERT INTO sessions (id, title, created_at, updated_at, model, system_prompt_id, settings_json)"
            " VALUES (?, ?, ?, ?, ?, NULL, '{}')",
            (session_id, title, now, now, model),
        )
        self._db.commit()
        return Session(
            id=session_id,
            title=title,
            created_at=now,
            updated_at=now,
            model=model,
            system_prompt_id=None,
            settings_json="{}",
        )

    def load_session(self, session_id: str) -> Session:
        rows = self._db.query("SELECT * FROM sessions WHERE id = ?", (session_id,))
        if not rows:
            raise StorageError(f"session not found: {session_id}")
        row = rows[0]
        session = Session(
            id=row["id"],
            title=row["title"],
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            model=row["model"],
            system_prompt_id=row["system_prompt_id"],
            settings_json=row["settings_json"] or "{}",
        )
        message_rows = self._db.query(
            "SELECT * FROM messages WHERE session_id = ? ORDER BY sequence", (session_id,)
        )
        for m in message_rows:
            try:
                metadata = json.loads(m["metadata_json"] or "{}")
            except ValueError as exc:
                raise StorageError(
                    f"corrupt message metadata in session {session_id}", debug_detail=str(exc)
                ) from exc
            if not isinstance(metadata, dict):
                raise StorageError(f"corrupt message metadata in session {session_id}")
            if m["role"] not in ROLES:
                raise StorageError(f"corrupt message role in session {session_id}")
            session.messages.append(
                ChatMessage(
                    id=m["id"],
                    role=m["role"],
                    content=m["content"],
                    created_at=float(m["created_at"]),
                    tool_call_id=m["tool_call_id"],
                    metadata=metadata,
                )
            )
        return session

    def list_sessions(self, limit: int = 30, offset: int = 0) -> list[SessionSummary]:
        rows = self._db.query(
            "SELECT s.id, s.title, s.created_at, s.updated_at, s.model, COUNT(m.id) AS n"
            " FROM sessions s LEFT JOIN messages m ON m.session_id = s.id"
            " GROUP BY s.id ORDER BY s.updated_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
        return [
            SessionSummary(
                id=r["id"],
                title=r["title"],
                created_at=float(r["created_at"]),
                updated_at=float(r["updated_at"]),
                model=r["model"],
                message_count=int(r["n"]),
            )
            for r in rows
        ]

    def delete_session(self, session_id: str) -> bool:
        cur = self._db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        self._db.commit()
        return cur.rowcount > 0

    def rename_session(self, session_id: str, title: str) -> bool:
        """Set a session's display title (step 7 session management)."""
        title = title.strip()
        if not title:
            raise ValueError("session title must not be empty")
        cur = self._db.execute(
            "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
            (title, time.time(), session_id),
        )
        self._db.commit()
        return cur.rowcount > 0

    def get_last_session_id(self) -> str | None:
        summaries = self.list_sessions(limit=1)
        return summaries[0].id if summaries else None

    def update_session_settings(self, session_id: str, settings: dict, model: str | None = None) -> None:
        self._db.execute(
            "UPDATE sessions SET settings_json = ?, model = COALESCE(?, model), updated_at = ? WHERE id = ?",
            (json.dumps(settings), model, time.time(), session_id),
        )
        self._db.commit()

    # ---- messages ----

    def save_message(self, session_id: str, message: ChatMessage) -> None:
        """Persist one message atomically; retrying the same id is a no-op."""
        exists = self._db.query("SELECT 1 FROM messages WHERE id = ?", (message.id,))
        if exists:
            return
        seq_row = self._db.query(
            "SELECT COALESCE(MAX(sequence), 0) + 1 FROM messages WHERE session_id = ?",
            (session_id,),
        )
        sequence = int(seq_row[0][0]) if seq_row else 1
        try:
            with self._db.conn:  # transaction: message + session bookkeeping
                self._db.conn.execute(
                    "INSERT INTO messages (id, session_id, sequence, role, content, metadata_json,"
                    " tool_call_id, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        message.id,
                        session_id,
                        sequence,
                        message.role,
                        message.content,
                        json.dumps(message.metadata),
                        message.tool_call_id,
                        message.created_at,
                    ),
                )
                self._db.conn.execute(
                    "UPDATE sessions SET updated_at = ? WHERE id = ?", (message.created_at, session_id)
                )
                if message.role == "user":
                    self._db.conn.execute(
                        "UPDATE sessions SET title = COALESCE(title, ?) WHERE id = ?",
                        (message.content[:60], session_id),
                    )
        except Exception as exc:
            raise StorageError("message persistence failed", debug_detail=str(exc)) from exc

    def delete_message(self, message_id: str) -> bool:
        cur = self._db.execute("DELETE FROM messages WHERE id = ?", (message_id,))
        self._db.commit()
        return cur.rowcount > 0