"""Agent runtime contracts (spec §5, §6.3, §8).

Design note (documented deviation): dataclass ``__post_init__`` validates
type shape only.  Range and semantic checks for user-supplied configuration
live in :func:`config_loader.loader.validate_config`, which reports
actionable issues instead of raising, so a bad value never prevents the
rest of the configuration from being read.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

# Allowed AgentState.status values (spec §5).
STATUS_IDLE = "idle"
STATUS_THINKING = "thinking"
STATUS_AWAITING_APPROVAL = "awaiting_approval"
STATUS_EXECUTING_TOOL = "executing_tool"
STATUS_COMPLETED = "completed"
STATUS_CANCELLED = "cancelled"
STATUS_FAILED = "failed"
AGENT_STATUSES = frozenset(
    {
        STATUS_IDLE,
        STATUS_THINKING,
        STATUS_AWAITING_APPROVAL,
        STATUS_EXECUTING_TOOL,
        STATUS_COMPLETED,
        STATUS_CANCELLED,
        STATUS_FAILED,
    }
)

APPROVAL_MODES = frozenset({"ask", "auto"})

# StopDecision actions (spec §6.3).
STOP_CONTINUE = "continue"
STOP_COMPLETE = "complete"
STOP_STOP = "stop"
# M-03: the step limit was reached while the model still wanted tools.
# Instead of failing the turn, the loop makes one final request with tools
# disabled and a system note asking for a progress summary.
STOP_SUMMARIZE = "summarize"


@dataclass(slots=True)
class AgentConfig:
    """Per-run agent limits and selections (spec §5 + §8 defaults).

    The last three fields extend spec §5 with the configurable loop limits
    listed in spec §8 (aggregate output cap, repeated-call cap, approval
    wait); they have safe defaults and do not change §5 field semantics.
    """

    max_steps: int = 20
    max_tool_calls: int = 30
    max_parallel_tools: int = 2
    tool_timeout_seconds: float = 30.0
    max_tool_output_chars: int = 20_000
    max_context_tokens: int | None = None
    # Spec §6.14: token budget for retrieved memory notes per turn.
    max_memory_context_tokens: int = 1000
    approval_mode: str = "ask"
    enabled_tools: list[str] = field(default_factory=list)
    enabled_skills: list[str] = field(default_factory=list)
    # Spec §8 loop limits, configurable:
    max_aggregate_tool_output_chars: int = 60_000
    max_repeated_identical_calls: int = 2
    approval_timeout_seconds: float = 120.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled_tools, list):
            raise ValueError("enabled_tools must be a list")
        if not isinstance(self.enabled_skills, list):
            raise ValueError("enabled_skills must be a list")


@dataclass(slots=True)
class AgentState:
    """Live status of one agent turn."""

    run_id: str
    session_id: str
    status: str = STATUS_IDLE
    step: int = 0
    tool_calls: int = 0
    started_at: float = field(default_factory=time.time)
    cancel_requested: bool = False
    last_error: str | None = None

    def __post_init__(self) -> None:
        if self.status not in AGENT_STATUSES:
            raise ValueError(f"invalid agent status: {self.status!r}")

    @classmethod
    def start(cls, session_id: str) -> "AgentState":
        return cls(run_id=uuid.uuid4().hex, session_id=session_id, status=STATUS_THINKING)


@dataclass(frozen=True, slots=True)
class StopDecision:
    """Result of :func:`agent.loop.should_continue` (added in step 2)."""

    action: str  # one of STOP_CONTINUE / STOP_COMPLETE / STOP_STOP / STOP_SUMMARIZE
    reason: str | None = None


@dataclass(slots=True)
class AgentResult:
    """Outcome of one agent turn (added in step 2 with the loop)."""

    run_id: str
    session_id: str
    status: str  # completed | cancelled | failed
    content: str = ""
    steps: int = 0
    tool_calls: int = 0
    error: str | None = None
    # M-03: completed-with-warning carrier — the turn finished, but a limit
    # was hit on the way (e.g. the step limit forced a tools-disabled
    # summary request).  ``error`` stays None for such turns.
    warning: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {STATUS_COMPLETED, STATUS_CANCELLED, STATUS_FAILED}:
            raise ValueError(f"invalid result status: {self.status!r}")