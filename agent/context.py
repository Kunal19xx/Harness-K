"""Context building for the agent loop (spec §6.4).

Step 2 scope: system prompt + session history.  Budget-aware compaction
(:func:`compact_history`) and skill/note retrieval land in steps 5 and 7;
the parameters exist now so call sites keep stable signatures.
"""
from __future__ import annotations

from typing import Sequence

from agent.prompts import SkillContext
from model.schemas import ChatMessage
from storage.sessions import Session
from tools.protocol import ToolResult


def estimate_message_tokens(messages: Sequence[ChatMessage]) -> int:
    """Rough token estimate (chars/4 plus per-message overhead), matching
    the UI's context estimate.
    """
    total = 0
    for m in messages:
        total += len(m.content) // 4 + 4
    return total


def build_model_messages(
    session: Session,
    system_prompt: str,
    skill_context: Sequence[SkillContext] = (),
    tool_results: Sequence[ToolResult] = (),
    budget: object | None = None,
) -> list[ChatMessage]:
    """Build the bounded message list for one model request.

    ``skill_context``, ``tool_results``, and ``budget`` are accepted for
    signature stability; skill instructions are composed into the system
    prompt in step 5, tool results are appended to ``session.messages``
    by the loop as they arrive, and budget-aware compaction arrives in
    step 7.
    """
    del skill_context, tool_results, budget
    messages: list[ChatMessage] = []
    if system_prompt.strip():
        messages.append(ChatMessage.create("system", system_prompt))
    messages.extend(session.messages)
    return messages