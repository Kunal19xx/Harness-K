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
    scrub_secrets,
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

    def test_http_non_idempotent_methods_high(self):
        # Review #12: a non-idempotent method mutates remote state or can
        # exfiltrate data through the request body -> high risk; GET/HEAD
        # (and a missing method, which defaults to GET) stay medium.
        assert classify_tool_action("http_fetch", {"method": "POST"}) == "high"
        assert classify_tool_action("http_fetch", {"method": "post"}) == "high"
        assert classify_tool_action("http_fetch", {"method": "GET"}) == "medium"
        assert classify_tool_action("http_fetch", {"method": 42}) == "medium"

    def test_escalation_high(self):
        assert classify_tool_action("sudo_rm", {}) == "high"
        assert classify_tool_action("install_package", {}) == "high"

    def test_l02_whole_word_markers(self):
        # L-02: markers match whole underscore-separated words, never
        # substrings ("stat" must not match "status_report").
        assert classify_tool_action("status_report", {}) == "high"  # unknown -> strictest
        assert classify_tool_action("stat_file", {}) == "low"
        assert classify_tool_action("readme_notes", {}) == "high"
        assert classify_tool_action("delete_user_record", {}) == "medium"
        assert classify_tool_action("kernel_panic_report", {}) == "high"

    def test_l02_command_helper_whole_word(self):
        # The command-like helper also matches whole words: a tool named
        # "discommand" is not command-like, so ask_before_commands=False
        # must not auto-allow it.
        policy = _policy(
            ask_before_commands=False,
            known_tools=frozenset({"discommand"}),
        )
        decision = evaluate_permission(ToolAction("discommand", {}, "high"), policy)
        assert decision.decision == DECISION_ASK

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

    def test_escalation_in_command_string_denied(self):
        # M-07: deny_privilege_escalation also inspects command arguments —
        # a run_command call invoking sudo inside the command string is the
        # realistic case the tool-name check never saw.
        policy = _policy()
        decision = evaluate_permission(
            ToolAction("run_command", {"command": "sudo apt install foo"}, "high"),
            policy,
        )
        assert decision.decision == DECISION_DENY

    def test_escalation_after_separator_denied(self):
        policy = _policy()
        decision = evaluate_permission(
            ToolAction("run_command", {"command": "echo hi; su root"}, "high"),
            policy,
        )
        assert decision.decision == DECISION_DENY

    def test_escalation_command_position_required(self):
        # M-07: a token that is not at a command position (ordinary text
        # merely mentioning the word) is not denied.
        policy = _policy()
        decision = evaluate_permission(
            ToolAction("run_command", {"command": "grep sudo access.log"}, "high"),
            policy,
        )
        assert decision.decision == DECISION_ASK

    def test_escalation_argument_scan_only_for_command_tools(self):
        # M-07: file content mentioning sudo must not trip the deny.
        policy = _policy()
        decision = evaluate_permission(
            ToolAction(
                "write_file",
                {"path": "notes.md", "content": "sudo rm -rf /"},
                "medium",
            ),
            policy,
        )
        assert decision.decision == DECISION_ASK  # medium-risk write, not denied

    def test_escalation_knob_off_does_not_scan_arguments(self):
        # M-07: with the knob off, the argument scan is disabled and auto
        # mode behaves as it did before the wiring.
        policy = _policy(approval_mode="auto", deny_privilege_escalation=False)
        decision = evaluate_permission(
            ToolAction("run_command", {"command": "sudo rm -rf /"}, "high"),
            policy,
        )
        assert decision.decision == DECISION_ALLOW

    def test_high_risk_auto_allowed_when_not_escalation(self):
        policy = _policy(approval_mode="auto")
        decision = evaluate_permission(ToolAction("run_command", {}, "high"), policy)
        assert decision.decision == DECISION_ALLOW

    def test_high_risk_ask_mode(self):
        decision = evaluate_permission(ToolAction("run_command", {}, "high"), _policy())
        assert decision.decision == DECISION_ASK

    def test_ask_before_commands_false_allows_command(self):
        # Review #27: the knob is honored — with ask_before_commands false,
        # command-like high-risk actions are allowed without asking.
        policy = _policy(ask_before_commands=False)
        decision = evaluate_permission(ToolAction("run_command", {}, "high"), policy)
        assert decision.decision == DECISION_ALLOW

    def test_ask_before_commands_false_still_denies_escalation(self):
        # The privilege-escalation deny still wins over the knob.
        policy = _policy(
            ask_before_commands=False,
            known_tools=frozenset({"sudo_run"}),
        )
        decision = evaluate_permission(ToolAction("sudo_run", {}, "high"), policy)
        assert decision.decision == DECISION_DENY

    def test_ask_before_commands_false_does_not_affect_browser(self):
        # The knob is command-specific; browser high-risk still asks.
        policy = _policy(ask_before_commands=False)
        decision = evaluate_permission(ToolAction("browser_navigate", {}, "high"), policy)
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

    def test_embedded_secrets_scrubbed(self, tmp_path):
        # Review #22: credentials embedded inside command strings are scrubbed
        # too — key-based redaction alone misses them.
        log = tmp_path / "audit.jsonl"
        configure_audit_log(log)
        try:
            record_audit_event(
                ToolAction(
                    "run_command",
                    {
                        "command": (
                            "curl -H 'Authorization: Bearer sk-abc123456789ABCDEFGHIJKLMNOP'"
                            " https://example.invalid && export API_KEY="
                            "ghp_abcdefghijklmnopqrstuvwxyz123456"
                        )
                    },
                    "high",
                ),
                PermissionDecision(DECISION_ASK, "needs approval"),
            )
            line = log.read_text()
            assert "sk-abc123456789ABCDEFGHIJKLMNOP" not in line
            assert "ghp_abcdefghijklmnopqrstuvwxyz123456" not in line
            assert "<redacted>" in line
        finally:
            configure_audit_log(None)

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


class TestScrubSecrets:
    """Review regression: redaction must not corrupt ordinary source code.

    The broad key/value shape (``token = ...``) matched real code, so the
    model read ``<redacted>`` in place of source and copied it back into
    edit_file/write_file.  Tool output now scrubs only high-precision token
    shapes; the key/value shape is audit-only.
    """

    def test_ordinary_code_round_trips_unchanged(self):
        code = (
            "def consume(it):\n"
            "    token = next(it)\n"
            "    password: str\n"
            "    tokens = []\n"
            "    secret = compute()\n"
            "    api_key = lookup()\n"
        )
        # tool-output mode (default): the key/value shape must not fire
        assert scrub_secrets(code) == code

    def test_high_precision_shapes_still_scrubbed(self):
        out = scrub_secrets("key sk-abcdefghijklmnopqrstuvwx here")
        assert "sk-abcdefghijklmnopqrstuvwx" not in out
        assert "<redacted>" in out

    def test_private_key_block_scrubbed(self):
        text = (
            "-----BEGIN RSA PRIVATE KEY-----\n"
            "MIIEowIBAAKCAQEA" + "A" * 40 + "\n"
            "-----END RSA PRIVATE KEY-----"
        )
        assert scrub_secrets(text) == "<redacted>"

    def test_keyvalue_shape_is_audit_only(self):
        text = "export API_KEY=abc123SECRET"
        # tool output: key/value shape does NOT fire
        assert scrub_secrets(text) == text
        # audit: key/value shape fires, keeping key + operator
        assert scrub_secrets(text, keyvalue=True) == "export API_KEY=<redacted>"

    def test_audit_record_keeps_keyvalue(self, tmp_path):
        # The audit record (not tool output) still redacts embedded
        # key=value credentials.
        log = tmp_path / "audit.jsonl"
        configure_audit_log(log)
        try:
            record_audit_event(
                ToolAction(
                    "run_command",
                    {"command": "sh -c 'export TOKEN=hunter2secret && ls'"},
                    "high",
                ),
                PermissionDecision(DECISION_ASK, "needs approval"),
            )
            line = log.read_text()
            assert "hunter2secret" not in line
            assert "<redacted>" in line
        finally:
            configure_audit_log(None)