"""Permission policy and risk classification (spec §6.12).

Deterministic rules based on tool name, group, and operation.  The model
cannot set or lower its own risk level.  Unknown tools or risk categories
deny by default; the strictest matching rule wins.  Approval interaction
(itself a step-3 concern) is represented by the ``ask`` decision only.
"""
from __future__ import annotations

import json
import os
import re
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
# Review #22: key-based redaction misses credentials embedded inside command
# strings or file content, so string values are also scrubbed for common
# credential shapes before truncation (fail-safe: over-redaction is fine).
#
# Two shapes are tracked separately (review: the broad key/value shape
# corrupted ordinary source code such as ``token = next(it)``):
#   * ``_SECRET_TOKEN_PATTERNS`` — high-precision credential shapes that
#     never collide with ordinary code; safe to apply to tool output.
#   * ``_SECRET_KEYVALUE_PATTERN`` — the broad ``key = value`` heuristic.
#     It matches code (``password: str``, ``tokens = []``), so it runs ONLY
#     on audit records, never on tool output the model reads back.
_SECRET_TOKEN_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"),  # OpenAI-style keys
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),  # GitHub PATs
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),  # AWS access key ids
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),  # Slack tokens
    re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]{16,}=*"),
    re.compile(  # PEM private-key blocks
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?"
        r"-----END [A-Z ]*PRIVATE KEY-----"
    ),
)
_SECRET_KEYVALUE_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|secret|token|password|passwd|credential)s?"
    r"(\s*[=:]\s*)(\S+)"
)


def scrub_secrets(text: str, *, keyvalue: bool = False) -> str:
    """Replace credential shapes in ``text`` with ``<redacted>``.

    High-precision token shapes (``sk-``, ``ghp_``, ``AKIA``, ``xox*``,
    ``Bearer``, private-key blocks) are always applied: they never collide
    with ordinary source code.  The broad ``key = value`` shape is applied
    only when ``keyvalue`` is set — audit records want it; tool output does
    not, because the model reads tool output back and may copy it into
    ``edit_file``/``write_file`` (redacting ``token = next(it)`` there would
    corrupt the user's file).
    """
    for pattern in _SECRET_TOKEN_PATTERNS:
        text = pattern.sub("<redacted>", text)
    if keyvalue:
        # key=value shape: keep the key and operator, redact the value.
        text = _SECRET_KEYVALUE_PATTERN.sub(
            lambda m: f"{m.group(1)}{m.group(2)}<redacted>", text
        )
    return text
# Long argument values (file content, patch text) are truncated so audit
# records stay minimal (spec §6.12).
_AUDIT_MAX_VALUE_CHARS = 2_000
# Audit log hardening (review #21): owner-only permissions, a size cap, and
# bounded rotation so the log cannot grow without limit or leak to others.
_AUDIT_LOG_MODE = 0o600
_MAX_AUDIT_LOG_BYTES = 5 * 1024 * 1024  # rotate once the log passes ~5 MiB
_AUDIT_LOG_BACKUPS = 5  # keep audit.log.1 .. audit.log.<BACKUPS>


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
        elif isinstance(value, str):
            # Review #22: scrub credential shapes embedded in the value
            # (command strings, file content), then truncate.  Audit records
            # keep the broad key/value shape (it cannot corrupt code the
            # model reads back).
            value = scrub_secrets(value, keyvalue=True)
            if len(value) > _AUDIT_MAX_VALUE_CHARS:
                out[key] = value[:_AUDIT_MAX_VALUE_CHARS] + f"... [truncated; {len(value)} chars total]"
            else:
                out[key] = value
        else:
            out[key] = value
    return out


def _has_marker(name: str, marker: str) -> bool:
    """Whole-word marker match (L-02).

    The marker must occupy complete underscore-separated segments of the
    tool name: ``stat`` matches ``stat_file`` but not ``status_report``,
    and ``install_package`` matches ``install_package_foo``.  Plain
    substring matching classified unrelated names by accident.
    """
    return re.search(r"(?:^|_)" + re.escape(marker) + r"(?:$|_)", name) is not None


def classify_tool_action(tool_name: str, arguments: Mapping[str, object]) -> RiskLevel:
    """Classify a requested action before execution.

    Deterministic rules from the tool name/group and argument shape.  The
    model cannot set or lower its own risk level.  Markers match whole
    underscore-separated words (L-02), never substrings.
    """
    lowered = tool_name.lower()
    # Privilege escalation and host-level operations are always high.
    if any(
        _has_marker(lowered, marker)
        for marker in ("sudo", "pkexec", "install_package", "system_service", "kernel")
    ):
        return "high"
    # Write-capable filesystem operations.
    if any(
        _has_marker(lowered, marker)
        for marker in ("write", "edit", "patch", "delete", "remove")
    ):
        return "medium"
    # Browser automation is network-capable: high.  HTTP APIs: medium — but
    # review #12: a non-idempotent method mutates remote state or can
    # exfiltrate data through the request body, so it is high risk.
    if _has_marker(lowered, "browser"):
        return "high"
    if lowered.startswith("http"):
        raw_method = arguments.get("method") if isinstance(arguments, Mapping) else None
        method = raw_method.strip().upper() if isinstance(raw_method, str) else "GET"
        if method in ("POST", "PUT", "PATCH", "DELETE"):
            return "high"
        return "medium"
    # Read-only filesystem operations are low risk.
    if any(
        _has_marker(lowered, marker)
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
    # M-07: the escalation check covers command arguments too — the realistic
    # case is a run_command call whose command string invokes
    # sudo/su/pkexec, which the tool-name check alone never saw.
    escalation = _looks_like_escalation(name) or (
        policy.deny_privilege_escalation
        and _looks_like_command(name)
        and _command_arguments_escalate(action.arguments)
    )
    if policy.deny_privilege_escalation and escalation:
        return PermissionDecision(DECISION_DENY, "privilege escalation denied")
    if policy.approval_mode == "auto" and not escalation:
        return PermissionDecision(DECISION_ALLOW, "auto mode")
    # Review #27: ask_before_commands governs command-like high-risk actions
    # (the knob was previously ignored — high risk always asked).  Symmetric
    # with how ask_before_workspace_writes governs medium-risk writes; the
    # privilege-escalation deny above still wins.
    if (
        not policy.ask_before_commands
        and not escalation
        and _looks_like_command(name)
    ):
        return PermissionDecision(DECISION_ALLOW, "commands permitted by policy")
    return PermissionDecision(DECISION_ASK, "high-risk action requires approval")


def _looks_like_escalation(tool_name: str) -> bool:
    # L-02: whole underscore-separated words, not substrings.
    lowered = tool_name.lower()
    return any(
        _has_marker(lowered, marker)
        for marker in ("sudo", "pkexec", "privilege", "system_service", "kernel")
    )


# M-07: privilege-escalation tokens inside command strings.  A token must
# sit at a command position (start of string, or after a shell separator,
# operator, or quote) so ordinary text that merely mentions the word
# ("grep sudo log") is not denied.  Defense in depth only — the sandbox is
# the real boundary, and shell tricks (aliases, encoding) are not caught
# here.
_ESCALATION_COMMAND_RE = re.compile(
    r"""(?:^|[;&|(`"']|\$\(|&&|\|\|)\s*"""
    r"""(sudo|pkexec|doas|runas|su)(?=$|[\s;&|)`"'])""",
    re.IGNORECASE,
)


def _command_arguments_escalate(arguments: Mapping[str, object]) -> bool:
    """True when a command-like tool's arguments carry an escalation token
    (e.g. ``run_command`` with ``command="sudo ..."``).
    """
    for value in arguments.values():
        if isinstance(value, str) and _ESCALATION_COMMAND_RE.search(value):
            return True
    return False


def _looks_like_command(tool_name: str) -> bool:
    """Command-like tool names (the terminal tool; review #27).

    M-07: also gates argument inspection — only command-like tools have
    their arguments scanned for escalation tokens, so file content
    mentioning "sudo" never trips the deny.
    """
    # L-02: whole underscore-separated words, not substrings.
    lowered = tool_name.lower()
    return any(
        _has_marker(lowered, marker)
        for marker in ("command", "shell", "terminal")
    )


_audit_path: Path | None = None


def configure_audit_log(path: Path | None) -> None:
    """Set the audit log location (application startup).  None disables."""
    global _audit_path
    _audit_path = Path(path) if path is not None else None


def _rotate_audit_log() -> None:
    """Rotate ``audit.log`` past the size cap, keeping bounded backups.

    ``audit.log`` -> ``audit.log.1`` -> ... -> ``audit.log.N`` (oldest dropped).
    Best-effort: rotation failures never break the agent loop.
    """
    if _audit_path is None:
        return
    try:
        if _audit_path.stat().st_size < _MAX_AUDIT_LOG_BYTES:
            return
        for i in range(_AUDIT_LOG_BACKUPS - 1, 0, -1):
            src = _audit_path.with_name(f"{_audit_path.name}.{i}")
            if src.exists():
                src.replace(_audit_path.with_name(f"{_audit_path.name}.{i + 1}"))
        _audit_path.replace(_audit_path.with_name(f"{_audit_path.name}.1"))
    except OSError:
        pass


def record_audit_event(
    action: ToolAction,
    decision: PermissionDecision,
    result=None,
) -> None:
    """Write a minimal redacted audit record for a sensitive action.

    Records timestamp, tool, normalized (redacted) arguments, policy
    decision, and outcome.  Failures never break the agent loop.

    Hardening (review #21): the log is created and appended owner-only
    (0600), rotated once it passes the size cap, and kept to a bounded
    number of backups so it cannot grow without limit.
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
        _rotate_audit_log()
        # O_CREAT|O_APPEND with mode 0600 creates the log owner-only; the
        # chmod below also repairs a pre-existing log with looser perms and
        # defeats an unusual umask reducing the creation mode.
        fd = os.open(str(_audit_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, _AUDIT_LOG_MODE)
        with os.fdopen(fd, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str, sort_keys=True) + "\n")
        try:
            os.chmod(_audit_path, _AUDIT_LOG_MODE)
        except OSError:
            pass
    except OSError:
        pass