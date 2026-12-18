"""Context building for the agent loop (spec §6.4, §8 step 4).

The session store is the canonical history; what the model sees is a
*budgeted projection* of it.  :func:`compact_history` bounds that
projection without ever splitting an assistant tool-call group from its
tool results, and without mutating the session.
"""
from __future__ import annotations

from typing import Sequence

from agent.prompts import SkillContext
from model.schemas import ChatMessage
from storage.sessions import Session
from tools.protocol import ToolResult

# Minimum number of trailing messages always kept, even when they alone
# exceed the budget (a bounded recent window; spec §15 "bounded by
# configured history").
MIN_RECENT_MESSAGES = 8


def estimate_message_tokens(messages: Sequence[ChatMessage]) -> int:
    """Rough token estimate (chars/4 plus per-message overhead), matching
    the UI's context estimate.
    """
    total = 0
    for m in messages:
        total += len(m.content) // 4 + 4
    return total


def _has_tool_calls(message: ChatMessage) -> bool:
    calls = message.metadata.get("tool_calls") if message.metadata else None
    return bool(calls)


def compact_history(
    messages: Sequence[ChatMessage],
    budget_tokens: int,
    min_recent: int = MIN_RECENT_MESSAGES,
) -> tuple[list[ChatMessage], int]:
    """Bound ``messages`` for one model request.

    Keeps the newest messages whose estimate fits ``budget_tokens``;
    older messages are dropped from the front **in whole groups** — an
    assistant message carrying tool calls is never dropped while its
    tool-result messages survive (that would orphan tool results and
    violate the message contract).  The trailing ``min_recent`` messages
    are always kept even if they alone exceed the budget.

    Returns ``(kept, omitted_count)``.  The session is never mutated.
    """
    if budget_tokens <= 0:
        return list(messages), 0
    n = len(messages)
    if n == 0:
        return [], 0
    estimates = [len(m.content) // 4 + 4 for m in messages]
    total = sum(estimates)
    if total <= budget_tokens:
        return list(messages), 0

    # Walk from the front, dropping groups while over budget.  A group is
    # either one plain message or an assistant tool-call message plus its
    # contiguous run of tool results.  Dropping stops at the trailing
    # recent window even if the budget is still exceeded (a bounded window
    # beats an unbounded prompt).
    kept_from = 0
    used = total
    stop_at = n - min(min_recent, n)
    while kept_from < stop_at and used > budget_tokens:
        msg = messages[kept_from]
        if msg.role == "tool":
            # Stray tool result whose assistant was already dropped: it
            # is orphaned, so drop it too.
            used -= estimates[kept_from]
            kept_from += 1
            continue
        end = kept_from + 1
        if msg.role == "assistant" and _has_tool_calls(msg):
            while end < n and messages[end].role == "tool":
                end += 1
        group_size = sum(estimates[kept_from:end])
        used -= group_size
        kept_from = end
    return list(messages[kept_from:]), kept_from


def build_model_messages(
    session: Session,
    system_prompt: str,
    skill_context: Sequence[SkillContext] = (),
    tool_results: Sequence[ToolResult] = (),
    budget: object | None = None,
) -> list[ChatMessage]:
    """Build the bounded message list for one model request.

    ``skill_context`` and ``tool_results`` are accepted for signature
    stability (skills are composed into the system prompt in step 5;
    tool results are appended to ``session.messages`` by the loop).  When
    ``budget`` is a positive int, the history is compacted to fit it
    (step 7) and a marker message records how much was omitted; the
    session itself is never truncated.
    """
    del skill_context, tool_results
    messages: list[ChatMessage] = []
    if system_prompt.strip():
        messages.append(ChatMessage.create("system", system_prompt))
    history = list(session.messages)
    if isinstance(budget, int) and budget > 0:
        kept, omitted = compact_history(history, budget)
        if omitted:
            messages.append(
                ChatMessage.create(
                    "system",
                    f"[context compacted: {omitted} older message(s) omitted "
                    "to stay within the configured budget]",
                )
            )
        history = kept
    messages.extend(history)
    return messages