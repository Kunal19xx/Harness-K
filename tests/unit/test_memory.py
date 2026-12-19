"""Unit tests for user-managed memory notes (spec §6.14, step 7)."""
from __future__ import annotations

import sqlite3

import pytest

from errors import StorageError
from memory.manager import (
    MAX_CONTENT_CHARS,
    MAX_TITLE_CHARS,
    MemoryStore,
    _FTS_TABLE,
)
from memory.retrieval import (
    MAX_SNIPPET_CHARS,
    build_memory_context,
    search_notes,
)
from storage.database import initialize_database


@pytest.fixture()
def store(tmp_path):
    db = initialize_database(tmp_path / "data" / "test.db")
    yield MemoryStore(db)
    db.close()


@pytest.fixture()
def lexical_store(tmp_path):
    """An independent store whose FTS table is removed, forcing the
    lexical search path."""
    db = initialize_database(tmp_path / "data" / "lexical.db")
    store = MemoryStore(db)
    store._db.conn.execute(f"DROP TABLE {_FTS_TABLE}")
    store._db.conn.execute("DROP TRIGGER IF EXISTS notes_ai")
    store._db.conn.execute("DROP TRIGGER IF EXISTS notes_ad")
    store._db.conn.execute("DROP TRIGGER IF EXISTS notes_au")
    store._db.commit()
    store._fts_available = False
    yield store
    db.close()


# ---------- CRUD ----------


def test_save_and_get_note(store):
    note = store.save_note("Deploy checklist", "Run migrations first.", tags=("ops", "#deploy"))
    assert note.id and note.title == "Deploy checklist"
    assert note.tags == ("ops", "deploy")  # '#' stripped, deduped
    fetched = store.get_note(note.id)
    assert fetched is not None
    assert fetched.content == "Run migrations first."
    assert fetched.created_at <= fetched.updated_at


def test_update_note_changes_only_given_fields(store):
    note = store.save_note("Title", "Old content", tags=("a",))
    updated = store.update_note(note.id, content="New content")
    assert updated.title == "Title"
    assert updated.content == "New content"
    assert updated.tags == ("a",)
    assert updated.updated_at >= note.updated_at
    updated2 = store.update_note(note.id, title="New title")
    assert updated2.title == "New title"
    assert updated2.content == "New content"


def test_update_missing_note_raises(store):
    with pytest.raises(StorageError):
        store.update_note("nonexistent", title="x")


def test_delete_note(store):
    note = store.save_note("Bye", "content")
    assert store.delete_note(note.id) is True
    assert store.get_note(note.id) is None
    assert store.delete_note(note.id) is False


def test_list_notes_bounded_and_newest_first(store):
    for i in range(5):
        store.save_note(f"Note {i}", f"content {i}")
    listed = store.list_notes(limit=3)
    assert len(listed) == 3
    assert listed[0].title == "Note 4"  # newest first
    assert store.count_notes() == 5


def test_note_validation_bounds(store):
    with pytest.raises(ValueError):
        store.save_note("", "content")
    with pytest.raises(ValueError):
        store.save_note("x" * (MAX_TITLE_CHARS + 1), "content")
    with pytest.raises(ValueError):
        store.save_note("t", "x" * (MAX_CONTENT_CHARS + 1))
    with pytest.raises(ValueError):
        store.save_note("t", "c", tags=tuple(f"tag{i}" for i in range(17)))


# ---------- search ----------


def test_fts_search_finds_relevant_note(store):
    assert store.fts_available is True
    store.save_note("Python packaging", "Use uv for venv creation and locking.", tags=("python",))
    store.save_note("Grocery list", "Milk, eggs, bread.")
    hits = store.fts_search("uv venv", limit=5)
    assert len(hits) == 1
    assert hits[0].title == "Python packaging"


def test_fts_query_cannot_inject_syntax(store):
    store.save_note("Note", "plain content here")
    # FTS operators must be treated as literal text, never syntax.
    hits = store.fts_search('NEAR("a" OR b)', limit=5)
    assert hits == []  # no match, and no exception


def test_fts_search_stopwords_do_not_match_unrelated_notes(store):
    # M-06: a note that only shares stopwords with the query must not be
    # retrieved; only salient terms (>= 3 chars, not stopwords) match.
    store.save_note("Migration runbook", "The migration script moves tables.")
    store.save_note("Chat log", "Do you remember the thing we discussed?")
    hits = store.fts_search("how do I run the migration", limit=5)
    titles = [h.title for h in hits]
    assert "Migration runbook" in titles
    assert "Chat log" not in titles


def test_all_stopword_query_returns_nothing(store):
    # M-06: a query with no remaining salient term matches nothing rather
    # than dragging in every note.
    store.save_note("Any note", "the and of is are here")
    assert store.fts_search("how do I do that", limit=5) == []
    # Short words alone are not salient either.
    assert store.fts_search("uv pi", limit=5) == []


def test_lexical_fallback(lexical_store):
    lexical_store.save_note("Python packaging", "Use uv for venv creation.", tags=())
    lexical_store.save_note("Grocery list", "Milk, eggs, bread.")
    hits = lexical_store.lexical_search("uv", limit=5)
    assert len(hits) == 1
    assert hits[0].title == "Python packaging"
    # LIKE wildcards in the query are escaped, not interpreted.
    assert lexical_store.lexical_search("%", limit=5) == []


def test_search_notes_prefers_fts_and_falls_back(store, lexical_store):
    store.save_note("Release process", "Tag the commit, then build wheels.")
    lexical_store.save_note("Release process", "Tag the commit, then build wheels.")
    assert store.fts_available and not lexical_store.fts_available
    assert len(search_notes(store, "wheels", limit=5)) == 1
    assert len(search_notes(lexical_store, "wheels", limit=5)) == 1


def test_search_empty_query_returns_nothing(store):
    store.save_note("Everything note", "matches any query")
    assert search_notes(store, "", limit=5) == []
    assert search_notes(store, "   ", limit=5) == []


def test_search_limit_bounded(store):
    for i in range(12):
        store.save_note(f"Note {i}", f"common term {i}")
    assert len(search_notes(store, "common", limit=50)) <= 8  # MAX_RESULTS cap


# ---------- retrieval context ----------


def test_build_memory_context_respects_budget(store):
    for i in range(6):
        store.save_note(f"Note {i}", ("matching content " * 60) + str(i))
    snippets = build_memory_context(store, "matching", token_budget=200)
    assert 0 < len(snippets) <= 8
    # every snippet bounded; total stays near the budget
    total_chars = sum(len(s.snippet) for s in snippets)
    assert total_chars <= 200 * 4 + 64
    for s in snippets:
        assert len(s.snippet) <= MAX_SNIPPET_CHARS + 4  # ellipsis slack


def test_build_memory_context_snippet_is_excerpt(store):
    long_content = "head " + "matching tail " * 100
    store.save_note("Long", long_content)
    snippets = build_memory_context(store, "matching tail", token_budget=1000)
    assert len(snippets) == 1
    assert len(snippets[0].snippet) <= MAX_SNIPPET_CHARS + 4
    assert "matching tail" in snippets[0].snippet
    assert snippets[0].title == "Long"
    assert snippets[0].note_id  # provenance


def test_build_memory_context_empty_query_empty(store):
    store.save_note("Note", "content")
    assert build_memory_context(store, "", token_budget=1000) == []
    assert build_memory_context(store, "   ", token_budget=1000) == []


def test_build_memory_context_no_match_empty(store):
    store.save_note("Note", "content about bananas")
    assert build_memory_context(store, "quantum chromodynamics", token_budget=1000) == []


def test_retrieval_failure_never_raises(store, monkeypatch):
    def boom(*args, **kwargs):
        raise sqlite3.OperationalError("db on fire")

    monkeypatch.setattr(store, "fts_search", boom)
    # lexical fallback still answers (FTS flag stays on but search degrades)
    store.save_note("Note", "fallback content")
    assert len(search_notes(store, "fallback", limit=5)) == 1