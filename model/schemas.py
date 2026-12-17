"""Model-facing data contracts (spec §5, §6.2).

Normalized message and event types shared by the model client, the agent
loop, and storage.  All model- and tool-originated data must pass through
these validated structures before use.
"""
from __future__ import annotations

import enum
import time
import uuid
from dataclasses import dataclass, field

from tools.protocol import ToolCall

ROLES = frozenset({"system", "user", "assistant", "tool"})


@dataclass(slots=True)
class ChatMessage:
    """One conversation message.

    Reasoning text may be retained in ``metadata`` for display only; it is
    never a tool instruction.
    """

    id: str
    role: str
    content: str
    created_at: float
    tool_call_id: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("message id must be non-empty")
        if self.role not in ROLES:
            raise ValueError(f"invalid message role: {self.role!r}")

    @classmethod
    def create(
        cls,
        role: str,
        content: str,
        *,
        tool_call_id: str | None = None,
        metadata: dict[str, object] | None = None,
    ) -> "ChatMessage":
        """Build a message with a fresh id and timestamp."""
        return cls(
            id=uuid.uuid4().hex,
            role=role,
            content=content,
            created_at=time.time(),
            tool_call_id=tool_call_id,
            metadata=metadata if metadata is not None else {},
        )


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """One model offered by the configured endpoint."""

    id: str
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class HealthStatus:
    """Compact reachability result for the model endpoint."""

    ok: bool
    detail: str = ""
    latency_seconds: float | None = None


class ModelEventKind(enum.StrEnum):
    """Normalized kinds of streamed provider events."""

    CONTENT_DELTA = "content_delta"
    REASONING_DELTA = "reasoning_delta"
    TOOL_CALL_DELTA = "tool_call_delta"
    USAGE = "usage"
    TIMING = "timing"
    FINISH = "finish"
    ERROR = "error"


@dataclass(slots=True)
class ToolCallDelta:
    """One streamed fragment of a tool call.

    ``index`` is stable across fragments of the same call; ``call_id`` and
    ``name`` may arrive in a later fragment than ``arguments_fragment``.
    """

    index: int
    call_id: str | None = None
    name: str | None = None
    arguments_fragment: str = ""


@dataclass(slots=True)
class ModelEvent:
    """One normalized event yielded by the streaming model client."""

    kind: ModelEventKind
    text: str = ""
    delta: ToolCallDelta | None = None
    finish_reason: str | None = None
    usage: dict[str, int] | None = None
    timing: dict[str, float] | None = None
    error: str | None = None


@dataclass(slots=True)
class ModelResponse:
    """Fully assembled response from one completion request."""

    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, int] | None = None
    timing: dict[str, float] | None = None


@dataclass(frozen=True, slots=True)
class ModelTool:
    """Provider-neutral tool description in OpenAI function-call format."""

    name: str
    description: str
    parameters: dict[str, object] = field(default_factory=dict)

    def to_openai(self) -> dict[str, object]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }