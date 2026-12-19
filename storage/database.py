"""SQLite persistence foundation (spec §6.13).

WAL mode, foreign keys, busy timeout, and versioned schema migrations.
Data lives under ``~/.local/share/<app-name>/`` with restrictive
permissions.  No secrets are stored here.  Corruption is reported as a
recoverable startup error; the database is never silently overwritten.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from errors import StorageError

SCHEMA_VERSION = 3

_MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    model TEXT,
    system_prompt_id TEXT,
    settings_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    sequence INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    UNIQUE (session_id, sequence)
);

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    started_at REAL NOT NULL,
    ended_at REAL,
    summary TEXT
);

CREATE TABLE IF NOT EXISTS tool_events (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    tool_name TEXT NOT NULL,
    arguments_redacted_json TEXT NOT NULL DEFAULT '{}',
    result_summary TEXT,
    status TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    relative_path TEXT NOT NULL,
    media_type TEXT,
    size INTEGER,
    checksum TEXT,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_session ON messages (session_id, sequence);
CREATE INDEX IF NOT EXISTS idx_runs_session ON runs (session_id);
CREATE INDEX IF NOT EXISTS idx_tool_events_run ON tool_events (run_id);
""",
    ),
    (
        2,
        """
CREATE TABLE IF NOT EXISTS notes (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    tags_json TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_notes_updated ON notes (updated_at DESC);
""",
    ),
    (
        # L-06 downgrade note: this migration runs `ALTER TABLE ... ADD
        # COLUMN` inside `executescript` (which implicitly commits any
        # open transaction first).  SQLite cannot undo the column
        # automatically.  To downgrade to schema v2, run
        #     ALTER TABLE messages DROP COLUMN tool_call_id;
        # (SQLite >= 3.35) against a copy of the database, or rebuild the
        # table.  Older binaries ignore the extra column, so downgrading
        # the app usually needs no database change at all.
        3,
        """
ALTER TABLE messages ADD COLUMN tool_call_id TEXT;
""",
    ),
]


@dataclass
class Database:
    """Thin wrapper around one SQLite connection."""

    path: Path
    conn: sqlite3.Connection

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        try:
            return self.conn.execute(sql, params)
        except sqlite3.Error as exc:
            raise StorageError("database write failed", debug_detail=str(exc)) from exc

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        try:
            return self.conn.execute(sql, params).fetchall()
        except sqlite3.Error as exc:
            raise StorageError("database query failed", debug_detail=str(exc)) from exc

    def commit(self) -> None:
        try:
            self.conn.commit()
        except sqlite3.Error as exc:
            raise StorageError("database commit failed", debug_detail=str(exc)) from exc

    def close(self) -> None:
        try:
            self.conn.close()
        except sqlite3.Error:
            pass

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def initialize_database(path: Path) -> Database:
    """Open or create the application database and apply migrations.

    Creates parent directories with restrictive (0700) permissions.  A
    corrupt database raises :class:`StorageError`; it is never overwritten.
    """
    path = Path(path)
    parent = path.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
        parent.chmod(0o700)
    except OSError as exc:
        raise StorageError(f"cannot prepare data directory", debug_detail=str(exc)) from exc

    try:
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error as exc:
        raise StorageError("cannot open database", debug_detail=str(exc)) from exc

    db = Database(path=path, conn=conn)
    try:
        for pragma in (
            "journal_mode = WAL",
            "foreign_keys = ON",
            "busy_timeout = 5000",
            "synchronous = NORMAL",
            # P-13: larger page cache and in-memory temp store — the DB is
            # small and read-heavy per turn (session load, note search), so
            # keeping pages cached cuts re-reads; temp tables never touch
            # disk for these query shapes.
            "cache_size = -8192",
            "temp_store = MEMORY",
        ):
            db.execute(f"PRAGMA {pragma}")
        check = db.query("PRAGMA quick_check")
        result = str(check[0][0]) if check else ""
        if result.lower() != "ok":
            raise StorageError(
                "database file appears corrupt; restore from backup or start a new data directory"
            )
        _apply_migrations(db)
        db.commit()
    except StorageError:
        db.close()
        raise
    except Exception as exc:
        db.close()
        raise StorageError("database initialization failed", debug_detail=str(exc)) from exc
    return db


def _apply_migrations(db: Database) -> None:
    row = db.query("PRAGMA user_version")
    current = int(row[0][0]) if row else 0
    for version, sql in _MIGRATIONS:
        if version <= current:
            continue
        try:
            db.conn.executescript(sql)
            db.execute(f"PRAGMA user_version = {version}")
        except sqlite3.Error as exc:
            raise StorageError(f"migration {version} failed", debug_detail=str(exc)) from exc