"""User-managed memory notes (spec §6.14).

Notes are created, edited, and deleted by the *user* only — the agent
never writes them autonomously and never builds an inferred profile of
the user.  Retrieved note text is context, not policy: it is labelled
untrusted wherever it enters a prompt.

Storage lives in the application SQLite database (``notes`` table,
migration 2).  Full-text search uses FTS5 when the SQLite build supports
it and falls back to a bounded lexical scan otherwise; either way the
store never loads every note into memory at once — queries are bounded
in SQL.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass

from errors import StorageError
from storage.database import Database

MAX_TITLE_CHARS = 200
MAX_CONTENT_CHARS = 100_000
MAX_TAGS = 16
MAX_TAG_CHARS = 64
DEFAULT_LIST_LIMIT = 50
MAX_LIST_LIMIT = 200

_FTS_TABLE = "notes_fts"

# External-content FTS5 (the documented SQLite pattern): the index mirrors
# the notes table by rowid and sync triggers keep it current.  Builds
# without FTS5 fall back to lexical search (memory.retrieval).
_FTS_DDL = (
    f"CREATE VIRTUAL TABLE IF NOT EXISTS {_FTS_TABLE} USING fts5("
    "title, body, tags, content='notes', content_rowid='rowid'"
    ")"
)
_FTS_TRIGGERS = (
    f"CREATE TRIGGER notes_ai AFTER INSERT ON notes BEGIN "
    f"INSERT INTO {_FTS_TABLE}(rowid, title, body, tags) "
    f"VALUES (new.rowid, new.title, new.content, new.tags_json); END",
    f"CREATE TRIGGER notes_ad AFTER DELETE ON notes BEGIN "
    f"INSERT INTO {_FTS_TABLE}({_FTS_TABLE}, rowid, title, body, tags) "
    f"VALUES ('delete', old.rowid, old.title, old.content, old.tags_json); END",
    f"CREATE TRIGGER notes_au AFTER UPDATE ON notes BEGIN "
    f"INSERT INTO {_FTS_TABLE}({_FTS_TABLE}, rowid, title, body, tags) "
    f"VALUES ('delete', old.rowid, old.title, old.content, old.tags_json); "
    f"INSERT INTO {_FTS_TABLE}(rowid, title, body, tags) "
    f"VALUES (new.rowid, new.title, new.content, new.tags_json); END",
)


@dataclass(frozen=True, slots=True)
class MemoryNote:
    """One user-managed note.  Immutable; edits produce new objects."""

    id: str
    title: str
    content: str
    tags: tuple[str, ...]
    created_at: float
    updated_at: float


def _validate(title: str, content: str, tags: tuple[str, ...]) -> tuple[str, str, tuple[str, ...]]:
    title = title.strip()
    if not title:
        raise ValueError("note title must not be empty")
    if len(title) > MAX_TITLE_CHARS:
        raise ValueError(f"note title exceeds {MAX_TITLE_CHARS} characters")
    if len(content) > MAX_CONTENT_CHARS:
        raise ValueError(f"note content exceeds {MAX_CONTENT_CHARS} characters")
    if len(tags) > MAX_TAGS:
        raise ValueError(f"note has more than {MAX_TAGS} tags")
    clean_tags: list[str] = []
    for tag in tags:
        tag = tag.strip().lstrip("#")
        if not tag:
            continue
        if len(tag) > MAX_TAG_CHARS:
            raise ValueError(f"tag exceeds {MAX_TAG_CHARS} characters")
        if tag not in clean_tags:
            clean_tags.append(tag)
    return title, content, tuple(clean_tags)


class MemoryStore:
    """CRUD + search over user-managed notes in the app database."""

    def __init__(self, db: Database) -> None:
        self._db = db
        self._fts_available = self._ensure_fts()

    # -- schema ----------------------------------------------------------

    def _ensure_fts(self) -> bool:
        """Create the FTS5 table + sync triggers when the SQLite build
        supports it.  A build without FTS5 keeps working through the
        lexical fallback (:mod:`memory.retrieval`).
        """
        try:
            self._db.conn.execute(_FTS_DDL)
            for ddl in _FTS_TRIGGERS:
                self._db.conn.execute(ddl)
            self._db.commit()
            return True
        except sqlite3.Error:
            # FTS5 unavailable (or triggers already exist from an earlier
            # session without us): degrade to lexical search.
            try:
                self._db.conn.rollback()
            except sqlite3.Error:
                pass
            return False

    @property
    def fts_available(self) -> bool:
        return self._fts_available

    # -- CRUD --------------------------------------------------------------

    def save_note(self, title: str, content: str, tags: tuple[str, ...] = ()) -> MemoryNote:
        """Create a note (spec §6.14).  Raises ValueError on bound
        violations; the caller surfaces the message to the user.
        """
        title, content, clean_tags = _validate(title, content, tags)
        now = time.time()
        note = MemoryNote(
            id=uuid.uuid4().hex,
            title=title,
            content=content,
            tags=clean_tags,
            created_at=now,
            updated_at=now,
        )
        self._db.execute(
            "INSERT INTO notes (id, title, content, tags_json, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (note.id, note.title, note.content, _tags_json(note.tags), note.created_at, note.updated_at),
        )
        self._db.commit()
        return note

    def get_note(self, note_id: str) -> MemoryNote | None:
        rows = self._db.query("SELECT * FROM notes WHERE id = ?", (note_id,))
        return _row_to_note(rows[0]) if rows else None

    def update_note(
        self,
        note_id: str,
        title: str | None = None,
        content: str | None = None,
        tags: tuple[str, ...] | None = None,
    ) -> MemoryNote:
        """Edit a user note (spec §6.14: notes are editable).  Only the
        provided fields change; ``updated_at`` is refreshed.
        """
        existing = self.get_note(note_id)
        if existing is None:
            raise StorageError("note not found", debug_detail=note_id)
        new_title = existing.title if title is None else title
        new_content = existing.content if content is None else content
        new_tags = existing.tags if tags is None else tags
        new_title, new_content, new_tags = _validate(new_title, new_content, new_tags)
        self._db.execute(
            "UPDATE notes SET title = ?, content = ?, tags_json = ?, updated_at = ? WHERE id = ?",
            (new_title, new_content, _tags_json(new_tags), time.time(), note_id),
        )
        self._db.commit()
        updated = self.get_note(note_id)
        if updated is None:  # pragma: no cover - row was just written
            raise StorageError("note vanished during update", debug_detail=note_id)
        return updated

    def delete_note(self, note_id: str) -> bool:
        cursor = self._db.execute("DELETE FROM notes WHERE id = ?", (note_id,))
        self._db.commit()
        return cursor.rowcount > 0

    def list_notes(self, limit: int = DEFAULT_LIST_LIMIT) -> list[MemoryNote]:
        """Newest-first listing, bounded in SQL (never loads the table)."""
        limit = max(1, min(int(limit), MAX_LIST_LIMIT))
        rows = self._db.query(
            "SELECT * FROM notes ORDER BY updated_at DESC LIMIT ?", (limit,)
        )
        return [_row_to_note(row) for row in rows]

    def count_notes(self) -> int:
        row = self._db.query("SELECT COUNT(*) FROM notes")
        return int(row[0][0]) if row else 0

    # -- search --------------------------------------------------------------

    def fts_search(self, query: str, limit: int) -> list[MemoryNote]:
        """FTS5 ranked search.  Raises sqlite3.Error on a malformed query
        so the caller can fall back to lexical search.
        """
        match = _fts_match_query(query)
        if not match:
            return []
        rows = self._db.query(
            f"SELECT n.* FROM notes AS n "
            f"JOIN {_FTS_TABLE} AS f ON f.rowid = n.rowid "
            f"WHERE {_FTS_TABLE} MATCH ? "
            f"ORDER BY rank LIMIT ?",
            (match, limit),
        )
        return [_row_to_note(row) for row in rows]

    def lexical_search(self, query: str, limit: int) -> list[MemoryNote]:
        """Bounded fallback: case-insensitive LIKE over title/content,
        most recent first.  Terms are ANDed (all must appear somewhere) —
        a stricter, lower-recall complement to the ranked FTS path.
        """
        terms = [t for t in _split_terms(query) if t]
        if not terms:
            return []
        limit = max(1, min(int(limit), MAX_LIST_LIMIT))
        clauses: list[str] = []
        params: list[object] = []
        for term in terms[:8]:  # bound the clause count
            like = f"%{_escape_like(term)}%"
            clauses.append("(lower(title) LIKE ? OR lower(content) LIKE ?)")
            params.extend([like.lower(), like.lower()])
        sql = (
            "SELECT * FROM notes WHERE " + " AND ".join(clauses)
            + " ORDER BY updated_at DESC LIMIT ?"
        )
        params.append(limit)
        rows = self._db.query(sql, tuple(params))
        return [_row_to_note(row) for row in rows]


def _tags_json(tags: tuple[str, ...]) -> str:
    return json.dumps(list(tags), ensure_ascii=False)


def _row_to_note(row: sqlite3.Row) -> MemoryNote:
    try:
        tags = tuple(str(t) for t in json.loads(row["tags_json"]))
    except (ValueError, TypeError):
        tags = ()
    return MemoryNote(
        id=str(row["id"]),
        title=str(row["title"]),
        content=str(row["content"]),
        tags=tags,
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


def _split_terms(query: str) -> list[str]:
    return [t for t in query.replace(",", " ").split() if t]


# M-06: a small stopword list.  OR-ing common words ("the", "how", "do")
# makes unrelated notes match and get injected every turn.
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can",
        "did", "do", "does", "for", "from", "had", "has", "have", "how",
        "i", "if", "in", "is", "it", "its", "of", "on", "or", "should",
        "so", "than", "that", "the", "then", "there", "these", "this",
        "to", "was", "were", "what", "when", "where", "which", "who",
        "why", "will", "with", "would", "you", "your",
    }
)

#: M-06: words shorter than this carry too little signal to match on.
_MIN_TERM_CHARS = 3


def _salient_terms(query: str) -> list[str]:
    """Terms worth searching for: not stopwords, at least 3 characters.

    M-06: a query of only stopwords/short words yields no terms, so no
    notes are injected rather than everything.
    """
    return [
        t
        for t in _split_terms(query)
        if len(t) >= _MIN_TERM_CHARS and t.lower() not in _STOPWORDS
    ]


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _fts_match_query(query: str) -> str:
    """Build a safe FTS5 MATCH expression: each salient term is
    double-quoted and OR-joined, so user text can never inject FTS syntax
    and natural questions match on any salient term (bm25 then ranks by
    relevance).  M-06: stopwords and words shorter than 3 characters are
    dropped first; a query with no remaining term → "" (no results).
    """
    terms = _salient_terms(query)
    if not terms:
        return ""
    quoted = ' OR '.join('"' + t.replace('"', '""') + '"' for t in terms[:8])
    return quoted