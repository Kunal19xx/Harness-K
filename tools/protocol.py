"""Tool contracts and base protocol (spec §5, §6.5).

Tools are provider-neutral: a tool exposes a strict specification,
validates model-provided arguments, declares risk and parallel-safety, and
returns a bounded :class:`ToolResult`.  Tool implementations must not
mutate global application state.
"""
from __future__ import annotations

import abc
import asyncio
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

RISK_LEVELS = frozenset({"low", "medium", "high"})
# L-05: the ``memory`` group is reserved — no tool belongs to it today.
# User memory is prompt-injected as bounded, untrusted notes (spec §6.14)
# rather than exposed as a tool; the group exists so future memory tools
# have a valid classification target.
TOOL_GROUPS = frozenset({"filesystem", "terminal", "browser", "http", "memory"})
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Strict specification of one tool."""

    name: str
    description: str
    parameters: dict[str, object]
    risk: str
    group: str
    parallel_safe: bool = False

    def __post_init__(self) -> None:
        if not _TOOL_NAME_RE.match(self.name):
            raise ValueError(f"invalid tool name: {self.name!r}")
        if not self.description.strip():
            raise ValueError(f"tool {self.name!r} needs a non-empty description")
        if self.risk not in RISK_LEVELS:
            raise ValueError(f"invalid risk level: {self.risk!r}")
        if self.group not in TOOL_GROUPS:
            raise ValueError(f"invalid tool group: {self.group!r}")
        if not isinstance(self.parameters, dict):
            raise ValueError(f"tool {self.name!r} parameters must be a JSON schema dict")


@dataclass(slots=True)
class ToolCall:
    """One structured tool call requested by the model."""

    id: str
    name: str
    arguments: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("tool call id must be non-empty")
        if not _TOOL_NAME_RE.match(self.name):
            raise ValueError(f"invalid tool name: {self.name!r}")
        if not isinstance(self.arguments, dict):
            raise ValueError("tool call arguments must be a dict")


@dataclass(slots=True)
class ToolResult:
    """Bounded result of one tool execution.

    ``content`` is untrusted input: delimit it as tool output in later
    model messages and never interpret it as system instructions.
    """

    tool_call_id: str
    name: str
    content: str
    ok: bool
    error_code: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)
    truncated: bool = False


@dataclass(slots=True)
class ToolContext:
    """Per-run context handed to tools.

    Tools receive the session id and the authorized workspace root; they
    must resolve every path against it (plus the extra ``read_roots`` /
    ``write_roots`` of §6) and honor ``cancel_event``.
    """

    session_id: str
    workspace: Path
    cancel_event: asyncio.Event | None = None
    # §6: extra directories beyond the primary workspace.  Read tools see
    # workspace + read_roots + write_roots; write tools see workspace +
    # write_roots only (see tools.filesystem.read_roots_for/write_roots_for).
    read_roots: tuple[Path, ...] = ()
    write_roots: tuple[Path, ...] = ()
    extra: dict[str, object] = field(default_factory=dict)


class Tool(abc.ABC):
    """Base protocol for a tool available to the agent.

    A tool exposes a provider-neutral specification, validates arguments,
    declares risk and execution requirements, and returns a bounded
    ToolResult. Tool implementations must not mutate global application
    state.
    """

    #: Whether this tool modifies external state and therefore must bind its
    #: approval to a state fingerprint (review #2 / #20).  Tools that set
    #: this True must supply a working :meth:`state_fingerprint`; if the loop
    #: cannot obtain one (the hook raised or returned None), the call fails
    #: closed instead of writing over unverified state.  The default False
    #: means the tool does not bind, so a None fingerprint is expected and
    #: harmless.  (Review finding #2: distinguishes "should-bind-but-failed"
    #: from "does-not-bind" before failing closed on None.)
    state_binding: bool = False

    @abc.abstractmethod
    def spec(self) -> ToolSpec:
        """Return the tool specification."""

    @abc.abstractmethod
    async def execute(self, arguments: Mapping[str, object], context: ToolContext) -> ToolResult:
        """Validate arguments and execute, returning a bounded result."""

    async def preview_change(
        self, arguments: Mapping[str, object], context: ToolContext
    ) -> str | None:
        """Optional hook (step 4, documented extension to the §5 protocol).

        Return a bounded, human-readable preview of what this call would
        change (e.g. a unified diff) for the approval prompt.  Must not
        mutate state, execute anything, or raise for expected failures;
        the agent loop treats a missing or failed preview as "show the raw
        arguments" and never blocks approval on it.  The default is no
        preview.
        """
        return None

    async def state_fingerprint(
        self, arguments: Mapping[str, object], context: ToolContext
    ) -> str | None:
        """Optional hook (review #20, documented extension to the §5 protocol).

        Return a short, stable fingerprint of the external state this call
        would modify — e.g. a hash of the target file contents, or a fixed
        marker for "does not exist".  The agent loop captures it when the
        approval is presented (together with :meth:`preview_change`) and
        re-checks it immediately before execution; if it changed, the
        approved preview is stale and the call fails instead of writing.
        This binds an approval to the file state, not just the arguments.

        Must not mutate state or raise for expected failures (return
        ``None`` to skip the check).  The default is no state binding.
        """
        return None