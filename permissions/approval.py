"""Approval interaction (spec §6.12).

When the permission policy returns ``ask`` for an action, the agent loop
calls :func:`request_approval` to present the exact action to the user and
await an explicit decision.  The decision is produced by a registered
handler (the Textual UI in the app; a fake in tests).

Hard rules:

* Approval applies only to the displayed action and its exact arguments;
  approval is never inferred from unrelated previous actions.
* Timeout means denial.  A missing handler fails closed (denial).
* The handler is injected at application startup via
  :func:`set_approval_handler`; there is no hidden global default that could
  silently approve anything.
"""
from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from permissions.policy import ToolAction

# A handler receives the request and returns an awaitable decision.
ApprovalHandler = Callable[["ApprovalRequest"], Awaitable["ApprovalResult"]]


@dataclass(slots=True)
class ApprovalRequest:
    """One action presented for approval, with its exact arguments.

    ``preview`` (step 4) optionally carries a bounded, human-readable
    rendering of the expected change — e.g. the unified diff for a file
    modification — derived from the exact arguments.  It is display-only;
    the approval still binds to ``arguments``.
    """

    request_id: str
    tool_name: str
    arguments: dict
    reason: str
    risk: str
    preview: str | None = None
    created_at: float = field(default_factory=time.time)

    def describe(self) -> str:
        """A concise, exact description of what is being approved."""
        import json

        try:
            args = json.dumps(self.arguments, sort_keys=True, default=str)
        except (TypeError, ValueError):
            args = str(self.arguments)
        return f"{self.tool_name}({args})"


@dataclass(slots=True)
class ApprovalResult:
    """The user's (or timeout's) decision for one approval request."""

    approved: bool
    reason: str = ""
    timed_out: bool = False


_handler: ApprovalHandler | None = None


def set_approval_handler(handler: ApprovalHandler | None) -> None:
    """Register the approval handler (application startup).  ``None`` clears
    it, which makes :func:`request_approval` fail closed.
    """
    global _handler
    _handler = handler


def get_approval_handler() -> ApprovalHandler | None:
    return _handler


async def request_approval(
    action: ToolAction,
    reason: str,
    timeout_seconds: float = 120.0,
    cancel_event: asyncio.Event | None = None,
    preview: str | None = None,
) -> ApprovalResult:
    """Present ``action`` for approval and await an explicit decision.

    ``cancel_event`` is a documented extension to the spec §6.12 signature:
    if the surrounding agent run is cancelled while approval is pending, the
    request is denied rather than blocking until the timeout.  Timeout means
    denial; a missing handler fails closed.  ``preview`` (step 4) is an
    optional display-only rendering of the expected change (e.g. a diff).
    """
    handler = _handler
    if handler is None:
        return ApprovalResult(
            approved=False, reason="no approval handler available; failing closed"
        )

    request = ApprovalRequest(
        request_id=uuid.uuid4().hex,
        tool_name=action.tool_name,
        arguments=dict(action.arguments),
        reason=reason,
        risk=action.risk,
        preview=preview,
    )

    async def _call() -> ApprovalResult:
        result = await handler(request)
        if not isinstance(result, ApprovalResult):
            # A misbehaving handler fails closed.
            return ApprovalResult(approved=False, reason="invalid approval response")
        return result

    call_task = asyncio.create_task(_call())
    try:
        if cancel_event is not None:
            cancel_task = asyncio.create_task(cancel_event.wait())
            done, _pending = await asyncio.wait(
                [call_task, cancel_task],
                timeout=timeout_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if call_task in done:
                return _safe_result(call_task)
            if cancel_task in done:
                return ApprovalResult(approved=False, reason="cancelled by user")
            return ApprovalResult(approved=False, reason="approval timed out", timed_out=True)
        try:
            return await asyncio.wait_for(call_task, timeout=timeout_seconds)
        except asyncio.TimeoutError:
            return ApprovalResult(approved=False, reason="approval timed out", timed_out=True)
    finally:
        if not call_task.done():
            call_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await call_task


def _safe_result(task: "asyncio.Task[ApprovalResult]") -> ApprovalResult:
    try:
        return task.result()
    except Exception:  # noqa: BLE001 — handler errors fail closed
        return ApprovalResult(approved=False, reason="approval handler failed")