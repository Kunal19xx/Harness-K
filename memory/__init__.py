"""User-managed memory (spec §6.14): notes, search, bounded retrieval."""
from memory.manager import MemoryNote, MemoryStore
from memory.retrieval import MemorySnippet, build_memory_context, search_notes

__all__ = [
    "MemoryNote",
    "MemoryStore",
    "MemorySnippet",
    "build_memory_context",
    "search_notes",
]