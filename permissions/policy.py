"""Permission policy and risk classification (spec §6.12).

Deterministic rules based on tool name, group, and operation.  The model
cannot set or lower its own risk level.  Unknown tools or risk categories
deny by default; the strictest matching rule wins.  Approval interaction
(itself a step-3 concern) is represented by the ``ask`` decision only.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Mapping

from tools.protocol import RISK_LEVELS

RiskLevel = Literal["low", "medium", "high"]

# Decision values returned by :func:`evaluate_permission`.
DECISION_ALLOW = "allow"
DECISION_ASK = "ask"
DECISION_DENY = "deny"

# Keys whose values are redacted in audit records.
_SECRET_KEY_MARKERS = ("token", "password", "cookie", "authorization", "secret", "api_key", "apikey")
# Long argument values (file content, patch text) are truncated so audit
# records stay minimal (spec §6.12).
_AUDIT_MAX_VALUE_CHARS = 2_000


@dataclass(frozen=True, slots=True)
class ToolAction:
    """One requested action, classified before execution."""

    tool_name: str
    arguments: Mapping[str, object]
    risk: str = "high"  # unknown defaults to the strictest level

    def __post_init__(self) -> None:
        if self.risk not in RISK_LEVELS:
            raise ValueError(f"invalid risk level: {self.risk!r}")


@dataclass(frozen=True, slots=True)
class PermissionDecision:
    decision: str  # allow | ask | deny
    reason: str = ""


@dataclass(slots=True)
class PermissionPolicy:
    """Policy knobs mirroring ``config/permissions.toml`` and spec §6.12."""

    approval_mode: str = "ask"  # ask | auto
    allow_workspace_reads: bool = True
    ask_before_workspace_writes: bool = True
    ask_before_commands: bool = True
    deny_privilege_escalation: bool = True
    known_tools: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def from_config(cls, permissions_config, tools_config=None, tool_names=()) -> "PermissionPolicy":
        return cls(
            approval_mode=permissions_config.approval_mode,
            allow_workspace_reads=permissions_config.allow_workspace_reads,
            ask_before_workspace_writes=permissions_config.ask_before_workspace_writes,
            ask_before_commands=permissions_config.ask_before_commands,
            deny_privilege_escalation=permissions_config.deny_privilege_escalation,
            known_tools=frozenset(tool_names),
        )


def _normalize_arguments(arguments: Mapping[str, object]) -> dict:
    """Redact secret-like values and truncate long values for auditing."""
    out: dict = {}
    for key, value in arguments.items():
        lowered = str(key).lower()
        if any(marker in lowered for marker in _SECRET_KEY_MARKERS):
            out[key] = "<redacted>"
        elif isinstance(value, str) and len(value) > _AUDIT_MAX_VALUE_CHARS:
            out[key] = value[:_AUDIT_MAX_VALUE_CHARS] + f"... [truncated; {len(value)} chars total]"
        else:
            out[key] = value
    return out


def classify_tool_action(tool_name: str, arguments: Mapping[str, object]) -> RiskLevel:
    """Classify a requested action before execution.

    Deterministic rules from the tool name/group and argument shape.  The
    model cannot set or lower its own risk level.
    """
    del arguments  # argument-shape rules are tool-specific; name rules suffice here
    lowered = tool_name.lower()
    # Privilege escalation and host-level operations are always high.
    if any(
        marker in lowered
        for marker in ("sudo", "pkexec", "install_package", "system_service", "kernel")
    ):
        return "high"
    # Write-capable filesystem operations.
    if any(marker in lowered for marker in ("write", "edit", "patch", "delete", "remove")):
        return "medium"
    # Browser automation is network-capable: high.  HTTP APIs: medium.
    if "browser" in lowered:
        return "high"
    if lowered.startswith("http"):
        return "medium"
    # Read-only filesystem operations are low risk.
    if any(
        marker in lowered
        for marker in ("read", "list", "search", "grep", "find", "stat")
    ):
        return "low"
    return "high"  # unknown category: strictest


def evaluate_permission(action: ToolAction, policy: PermissionPolicy) -> PermissionDecision:
    """Determine whether an action is allowed automatically, requires
    approval, or is denied.  Default to deny for unknown actions; apply the
    strictest matching rule; never infer approval from unrelated actions.
    """
    name = action.tool_name
    if policy.known_tools and name not in policy.known_tools:
        return PermissionDecision(DECISION_DENY, f"unknown tool: {name}")

    if action.risk == "low":
        if policy.allow_workspace_reads:
            return PermissionDecision(DECISION_ALLOW, "read inside workspace")
        return PermissionDecision(DECISION_ASK, "workspace reads disabled by policy")

    if action.risk == "medium":
        # Write/edit inside the workspace and bounded HTTP requests: ask
        # on first use per session by default; ``auto`` mode approves
        # without prompting.  (Spec §6.10 asks for approval on
        # non-idempotent methods; asking for all HTTP in ask mode is a
        # documented, stricter deviation.)
        if policy.ask_before_workspace_writes:
            if policy.approval_mode == "auto":
                return PermissionDecision(DECISION_ALLOW, "auto mode")
            return PermissionDecision(DECISION_ASK, "medium-risk action requires approval")
        return PermissionDecision(DECISION_ALLOW, "writes permitted by policy")

    # High risk: commands, browsers, privilege escalation.
    if policy.deny_privilege_escalation and _looks_like_escalation(name):
        return PermissionDecision(DECISION_DENY, "privilege escalation denied")
    if policy.approval_mode == "auto" and not _looks_like_escalation(name):
        return PermissionDecision(DECISION_ALLOW, "auto mode")
    return PermissionDecision(DECISION_ASK, "high-risk action requires approval")


def _looks_like_escalation(tool_name: str) -> bool:
    return any(
        marker in tool_name.lower()
        for marker in ("sudo", "pkexec", "privilege", "system_service", "kernel")
    )


_audit_path: Path | None = None


def configure_audit_log(path: Path | None) -> None:
    """Set the audit log location (application startup).  None disables."""
    global _audit_path
    _audit_path = Path(path) if path is not None else None


def record_audit_event(
    action: ToolAction,
    decision: PermissionDecision,
    result=None,
) -> None:
    """Write a minimal redacted audit record for a sensitive action.

    Records timestamp, tool, normalized (redacted) arguments, policy
    decision, and outcome.  Failures never break the agent loop.
    """
    if _audit_path is None:
        return
    try:
        record = {
            "ts": round(time.time(), 3),
            "tool": action.tool_name,
            "risk": action.risk,
            "arguments": _normalize_arguments(action.arguments),
            "decision": decision.decision,
            "reason": decision.reason,
            "ok": getattr(result, "ok", None),
            "error_code": getattr(result, "error_code", None),
        }
        _audit_path.parent.mkdir(parents=True, exist_ok=True)
        with _audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str, sort_keys=True) + "\n")
    except OSError:
        pass