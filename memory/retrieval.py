"""Bounded memory retrieval (spec §6.14).

``build_memory_context`` turns a user query into a small set of note
snippets with source metadata, within a token budget.  Retrieved text is
**not** system policy: callers must present it as untrusted user
content.  Nothing here loads every note into memory — search happens in
SQL (FTS5 or bounded lexical) and snippets are character-bounded.
"""
from __future__ import annotations

from dataclasses import dataclass

from memory.manager import MemoryNote, MemoryStore

DEFAULT_TOKEN_BUDGET = 1000
MAX_SNIPPET_CHARS = 400
MAX_RESULTS = 8
_CONTEXT_OVERHEAD_PER_NOTE = 12  # title/tag/source label overhead, rough


@dataclass(frozen=True, slots=True)
class MemorySnippet:
    """One retrieved note excerpt with its source metadata."""

    note_id: str
    title: str
    snippet: str
    tags: tuple[str, ...]
    score: float = 0.0


def _estimate_tokens(text: str) -> int:
    return len(text) // 4 + 4


def _split_terms(query: str) -> list[str]:
    return [t for t in query.replace(",", " ").split() if t]


def _snippet_for(note: MemoryNote, terms: list[str]) -> str:
    """Character-bounded excerpt around the first query-term hit; falls
    back to the note head when nothing matches (lexical LIKE hits can
    match on tags or case-folded text FTS did not see).
    """
    content = note.content.strip()
    if len(content) <= MAX_SNIPPET_CHARS:
        return content
    lower = content.lower()
    position = -1
    for term in terms:
        idx = lower.find(term.lower())
        if idx >= 0 and (position < 0 or idx < position):
            position = idx
    if position < 0:
        position = 0
    start = max(0, position - MAX_SNIPPET_CHARS // 4)
    end = min(len(content), start + MAX_SNIPPET_CHARS)
    excerpt = content[start:end].strip()
    if start > 0:
        excerpt = "…" + excerpt
    if end < len(content):
        excerpt = excerpt + "…"
    return excerpt


def search_notes(store: MemoryStore, query: str, limit: int = 5) -> list[MemoryNote]:
    """Search notes: FTS5 when available, lexical fallback otherwise
    (spec §6.14).  ``limit`` is bounded; an empty/whitespace query
    returns no notes rather than everything.
    """
    limit = max(1, min(int(limit), MAX_RESULTS))
    if not query or not query.strip():
        return []
    if store.fts_available:
        try:
            return store.fts_search(query, limit)
        except Exception:
            # Malformed/unsupported FTS expression: degrade, never fail
            # the turn over memory.
            pass
    return store.lexical_search(query, limit)


def build_memory_context(
    store: MemoryStore,
    query: str,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
) -> list[MemorySnippet]:
    """Retrieve relevant notes for ``query`` within ``token_budget``.

    Returns at most :data:`MAX_RESULTS` snippets, each bounded to
    :data:`MAX_SNIPPET_CHARS` characters, stopping as soon as the next
    snippet would exceed the budget.  An empty query yields no snippets
    (memory is never dumped wholesale into a prompt).
    """
    notes = search_notes(store, query, limit=MAX_RESULTS)
    if not notes:
        return []
    terms = _split_terms(query)
    budget = max(0, int(token_budget))
    snippets: list[MemorySnippet] = []
    used = 0
    for rank, note in enumerate(notes):
        excerpt = _snippet_for(note, terms)
        cost = _estimate_tokens(excerpt) + _CONTEXT_OVERHEAD_PER_NOTE
        if snippets and used + cost > budget:
            break  # keep at least the top result; never exceed budget after it
        if used + cost > budget and not snippets:
            # Top result must still fit: trim it to what the budget allows.
            allowed_chars = max(0, (budget - _CONTEXT_OVERHEAD_PER_NOTE - 4) * 4)
            if allowed_chars <= 0:
                break
            excerpt = excerpt[:allowed_chars].rstrip() + "…"
            cost = _estimate_tokens(excerpt) + _CONTEXT_OVERHEAD_PER_NOTE
        snippets.append(
            MemorySnippet(
                note_id=note.id,
                title=note.title,
                snippet=excerpt,
                tags=note.tags,
                score=float(len(notes) - rank),  # rank proxy; FTS order is by rank
            )
        )
        used += cost
    return snippets