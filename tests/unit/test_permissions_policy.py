"""Step 2 unit tests: permission classification and policy evaluation."""
from __future__ import annotations

import json
import stat

from config_loader.loader import PermissionsConfig
from permissions.policy import (
    DECISION_ALLOW,
    DECISION_ASK,
    DECISION_DENY,
    PermissionDecision,
    PermissionPolicy,
    ToolAction,
    classify_tool_action,
    configure_audit_log,
    evaluate_permission,
    record_audit_event,
)

KNOWN = frozenset({"read_file", "write_file", "run_command", "browser_navigate", "http_fetch"})


def _policy(**kw) -> PermissionPolicy:
    base = dict(approval_mode="ask", known_tools=KNOWN)
    base.update(kw)
    return PermissionPolicy(**base)


class TestClassify:
    def test_read_tools_low(self):
        assert classify_tool_action("read_file", {}) == "low"
        assert classify_tool_action("list_directory", {}) == "low"
        assert classify_tool_action("search_files", {}) == "low"

    def test_write_tools_medium(self):
        assert classify_tool_action("write_file", {}) == "medium"
        assert classify_tool_action("apply_patch", {}) == "medium"

    def test_commands_and_browser_high(self):
        assert classify_tool_action("run_command", {}) == "high"
        assert classify_tool_action("browser_navigate", {}) == "high"

    def test_http_medium(self):
        assert classify_tool_action("http_fetch", {}) == "medium"

    def test_escalation_high(self):
        assert classify_tool_action("sudo_rm", {}) == "high"
        assert classify_tool_action("install_package", {}) == "high"

    def test_unknown_category_high(self):
        assert classify_tool_action("mystery_tool", {}) == "high"


class TestEvaluate:
    def test_unknown_tool_denied(self):
        decision = evaluate_permission(ToolAction("ghost_tool", {}, "low"), _policy())
        assert decision.decision == DECISION_DENY

    def test_unknown_tool_allowed_when_no_known_set(self):
        policy = _policy(known_tools=frozenset())
        decision = evaluate_permission(ToolAction("read_file", {}, "low"), policy)
        assert decision.decision == DECISION_ALLOW

    def test_low_risk_read_allowed(self):
        decision = evaluate_permission(ToolAction("read_file", {}, "low"), _policy())
        assert decision.decision == DECISION_ALLOW

    def test_low_risk_read_ask_when_reads_disabled(self):
        policy = _policy(allow_workspace_reads=False)
        decision = evaluate_permission(ToolAction("read_file", {}, "low"), policy)
        assert decision.decision == DECISION_ASK

    def test_write_ask_mode(self):
        decision = evaluate_permission(ToolAction("write_file", {}, "medium"), _policy())
        assert decision.decision == DECISION_ASK

    def test_write_auto_mode_allowed(self):
        policy = _policy(approval_mode="auto")
        decision = evaluate_permission(ToolAction("write_file", {}, "medium"), policy)
        assert decision.decision == DECISION_ALLOW

    def test_write_allowed_when_no_ask_configured(self):
        policy = _policy(ask_before_workspace_writes=False)
        decision = evaluate_permission(ToolAction("write_file", {}, "medium"), policy)
        assert decision.decision == DECISION_ALLOW

    def test_escalation_denied(self):
        policy = _policy(approval_mode="auto")
        decision = evaluate_permission(ToolAction("sudo_run", {}, "high"), policy)
        assert decision.decision == DECISION_DENY

    def test_high_risk_auto_allowed_when_not_escalation(self):
        policy = _policy(approval_mode="auto")
        decision = evaluate_permission(ToolAction("run_command", {}, "high"), policy)
        assert decision.decision == DECISION_ALLOW

    def test_high_risk_ask_mode(self):
        decision = evaluate_permission(ToolAction("run_command", {}, "high"), _policy())
        assert decision.decision == DECISION_ASK


class TestFromConfig:
    def test_maps_permissions_config(self):
        cfg = PermissionsConfig(
            approval_mode="auto",
            allow_workspace_reads=False,
            ask_before_workspace_writes=False,
            ask_before_commands=True,
            deny_privilege_escalation=True,
        )
        policy = PermissionPolicy.from_config(cfg, tool_names=["read_file"])
        assert policy.approval_mode == "auto"
        assert policy.allow_workspace_reads is False
        assert policy.ask_before_workspace_writes is False
        assert policy.ask_before_commands is True
        assert policy.deny_privilege_escalation is True
        assert policy.known_tools == frozenset({"read_file"})


class TestAuditLog:
    def test_records_redacted_json_lines(self, tmp_path):
        log = tmp_path / "audit.jsonl"
        configure_audit_log(log)
        try:
            record_audit_event(
                ToolAction(
                    "write_file",
                    {"path": "a.txt", "password": "hunter2", "api_key": "k"},
                    "medium",
                ),
                PermissionDecision(DECISION_ASK, "needs approval"),
            )
            lines = log.read_text().strip().splitlines()
            assert len(lines) == 1
            record = json.loads(lines[0])
            assert record["tool"] == "write_file"
            assert record["decision"] == "ask"
            assert "hunter2" not in lines[0]
            assert record["arguments"]["api_key"] == "<redacted>"
        finally:
            configure_audit_log(None)

    def test_disabled_writes_nothing(self, tmp_path):
        configure_audit_log(None)
        record_audit_event(ToolAction("read_file", {}, "low"), PermissionDecision(DECISION_ALLOW, "x"))
        assert list(tmp_path.iterdir()) == []

    def test_long_values_truncated(self, tmp_path):
        """Step 4: write/patch arguments carry full file content; audit
        records stay minimal by truncating long string values."""
        log = tmp_path / "audit.jsonl"
        configure_audit_log(log)
        try:
            big = "x" * 5000
            record_audit_event(
                ToolAction("write_file", {"path": "a.txt", "content": big}, "medium"),
                PermissionDecision(DECISION_ASK, "needs approval"),
            )
            record = json.loads(log.read_text().strip())
            recorded = record["arguments"]["content"]
            assert "truncated" in recorded
            assert len(recorded) < 5000
        finally:
            configure_audit_log(None)

    def test_audit_log_owner_only(self, tmp_path):
        # Review #21: the audit log must be owner-only (0600).
        log = tmp_path / "audit.jsonl"
        configure_audit_log(log)
        try:
            record_audit_event(
                ToolAction("write_file", {"path": "a.txt"}, "medium"),
                PermissionDecision(DECISION_ASK, "x"),
            )
            assert stat.S_IMODE(log.stat().st_mode) == 0o600
        finally:
            configure_audit_log(None)

    def test_rotates_past_size_cap(self, tmp_path, monkeypatch):
        # Review #21: the log rotates past the size cap, keeping backups.
        monkeypatch.setattr("permissions.policy._MAX_AUDIT_LOG_BYTES", 50)
        log = tmp_path / "audit.jsonl"
        configure_audit_log(log)
        try:
            for i in range(3):
                record_audit_event(
                    ToolAction(
                        "write_file", {"path": f"f{i}.txt", "content": "x" * 500}, "medium"
                    ),
                    PermissionDecision(DECISION_ASK, "needs approval"),
                )
            assert (tmp_path / "audit.jsonl.1").exists()  # rotated at least once
            assert log.exists()  # current log still being written
        finally:
            configure_audit_log(None)