"""Unit tests for SQLite persistence (spec §6.13)."""
from __future__ import annotations

import stat

import pytest

from errors import StorageError
from model.schemas import ChatMessage
from storage.database import initialize_database
from storage.sessions import SessionStore


@pytest.fixture
def db(tmp_path):
    database = initialize_database(tmp_path / "data" / "test.db")
    try:
        yield database
    finally:
        database.close()


@pytest.fixture
def store(db):
    return SessionStore(db)


def test_pragmas_and_restrictive_permissions(db, tmp_path):
    mode = db.query("PRAGMA journal_mode")
    assert mode[0][0].lower() == "wal"
    fk = db.query("PRAGMA foreign_keys")
    assert fk[0][0] == 1
    # P-13: larger page cache (negative = KiB) and in-memory temp store.
    cache = db.query("PRAGMA cache_size")
    assert cache[0][0] == -8192
    temp_store = db.query("PRAGMA temp_store")
    assert temp_store[0][0] == 2  # MEMORY
    parent = tmp_path / "data"
    assert stat.S_IMODE(parent.stat().st_mode) == 0o700


def test_session_roundtrip(store):
    s = store.create_session(model="m1")
    m1 = ChatMessage.create("user", "hello")
    m2 = ChatMessage.create("assistant", "hi", metadata={"thinking": "t"})
    store.save_message(s.id, m1)
    store.save_message(s.id, m2)

    loaded = store.load_session(s.id)
    assert [m.id for m in loaded.messages] == [m1.id, m2.id]
    assert loaded.messages[1].metadata["thinking"] == "t"
    assert loaded.model == "m1"
    assert loaded.title == "hello"  # derived from first user message


def test_save_message_idempotent_retry(store):
    s = store.create_session()
    m = ChatMessage.create("user", "x")
    store.save_message(s.id, m)
    store.save_message(s.id, m)  # retry with the same stable id
    loaded = store.load_session(s.id)
    assert len(loaded.messages) == 1


def test_sequence_ordering_survives_reopen(tmp_path):
    db = initialize_database(tmp_path / "seq.db")
    try:
        store = SessionStore(db)
        s = store.create_session()
        for i in range(5):
            store.save_message(s.id, ChatMessage.create("user", f"m{i}"))
    finally:
        db.close()

    db2 = initialize_database(tmp_path / "seq.db")
    try:
        loaded = SessionStore(db2).load_session(s.id)
        assert [m.content for m in loaded.messages] == ["m0", "m1", "m2", "m3", "m4"]
    finally:
        db2.close()


def test_list_and_delete_with_cascade(store, db):
    s1 = store.create_session(title="one")
    s2 = store.create_session(title="two")
    store.save_message(s1.id, ChatMessage.create("user", "a"))
    store.save_message(s2.id, ChatMessage.create("user", "b"))

    summaries = store.list_sessions()
    assert {s.id for s in summaries} == {s1.id, s2.id}
    assert next(s for s in summaries if s.id == s1.id).message_count == 1

    assert store.delete_session(s1.id) is True
    assert store.delete_session(s1.id) is False
    rows = db.query("SELECT COUNT(*) FROM messages WHERE session_id = ?", (s1.id,))
    assert rows[0][0] == 0  # cascade removed dependent messages
    with pytest.raises(StorageError):
        store.load_session(s1.id)


def test_load_missing_session(store):
    with pytest.raises(StorageError):
        store.load_session("does-not-exist")


def test_update_session_settings(store):
    s = store.create_session()
    store.update_session_settings(s.id, {"system": "sys", "temp": 0.5}, model="m2")
    loaded = store.load_session(s.id)
    assert loaded.settings == {"system": "sys", "temp": 0.5}
    assert loaded.model == "m2"


def test_get_last_session_id(store):
    assert store.get_last_session_id() is None
    s = store.create_session()
    assert store.get_last_session_id() == s.id


def test_corrupt_database_is_recoverable_error(tmp_path):
    p = tmp_path / "bad.db"
    p.write_bytes(b"this is definitely not a sqlite database" * 100)
    with pytest.raises(StorageError):
        initialize_database(p)


def test_tool_call_id_roundtrips(store):
    """Review #2: tool messages must keep their ``tool_call_id`` across
    persistence, and assistant ``tool_calls`` must survive in metadata, so a
    reloaded agent session can re-send coherent tool history to the provider.
    """
    from model.client import messages_to_provider

    s = store.create_session()
    assistant = ChatMessage.create(
        "assistant",
        "",
        metadata={
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ]
        },
    )
    tool = ChatMessage.create(
        "tool", "file body", tool_call_id="call-1", metadata={"name": "read_file", "ok": True}
    )
    store.save_message(s.id, assistant)
    store.save_message(s.id, tool)

    loaded = store.load_session(s.id)
    assert loaded.messages[0].metadata["tool_calls"][0]["id"] == "call-1"
    assert loaded.messages[1].tool_call_id == "call-1"

    # The reloaded history must serialize to a coherent provider request:
    # the assistant carries tool_calls and the tool message its tool_call_id.
    payload = messages_to_provider(loaded.messages)
    assert payload[0].get("tool_calls", [{}])[0]["id"] == "call-1"
    assert payload[1]["role"] == "tool"
    assert payload[1]["tool_call_id"] == "call-1"


def test_tool_call_id_null_for_plain_messages(store):
    """Messages without a tool_call_id persist and reload as None (no crash)."""
    s = store.create_session()
    store.save_message(s.id, ChatMessage.create("user", "hi"))
    loaded = store.load_session(s.id)
    assert loaded.messages[0].tool_call_id is None