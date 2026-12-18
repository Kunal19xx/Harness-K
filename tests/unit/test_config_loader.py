"""Unit tests for config_loader.loader (spec §6.15, §12)."""
from __future__ import annotations

from pathlib import Path

import pytest

from config_loader.loader import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    load_config,
    validate_config,
)
from errors import ConfigError


def write_toml(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "settings.toml"
    p.write_text(text, encoding="utf-8")
    return p


def test_shipped_settings_file_loads():
    config = load_config(DEFAULT_CONFIG_PATH)
    assert config.model.base_url.startswith("http")
    assert config.agent.max_steps == 20
    assert config.tools.terminal is True
    assert config.unknown_sections == []
    assert validate_config(config) == [] or all(
        i.severity == "warning" for i in validate_config(config)
    )


def test_empty_file_gives_documented_defaults(tmp_path):
    config = load_config(write_toml(tmp_path, ""))
    assert config.model.base_url == "http://127.0.0.1:800"
    assert config.model.model == "qwen4-35b-a3b"
    assert config.model.temperature == 0.2
    assert config.model.request_timeout == 900.0
    assert config.app.default_mode == "chat"
    assert config.app.max_context_tokens == 100_000
    # Spec §8 loop-limit defaults:
    assert config.agent.max_steps == 20
    assert config.agent.max_tool_calls == 30
    assert config.agent.max_parallel_tools == 2
    assert config.agent.tool_timeout_seconds == 30.0
    assert config.agent.max_tool_output_chars == 20_000
    assert config.agent.max_aggregate_tool_output_chars == 60_000
    assert config.agent.max_repeated_identical_calls == 2
    assert config.agent.approval_timeout_seconds == 120.0
    assert config.sandbox.default_profile == "workspace"
    assert config.sandbox.network is False
    assert config.permissions.approval_mode == "ask"
    assert config.tools.browser is False
    assert config.tools.http is False


def test_toml_overrides(tmp_path):
    text = """
[model]
base_url = "http://127.0.0.1:9999"
temperature = 0.7

[agent]
max_steps = 5

[tools]
browser = true
"""
    config = load_config(write_toml(tmp_path, text))
    assert config.model.base_url == "http://127.0.0.1:9999"
    assert config.model.temperature == 0.7
    assert config.agent.max_steps == 5
    assert config.tools.browser is True
    # Untouched keys keep defaults:
    assert config.agent.max_tool_calls == 30


def test_env_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_AGENT_BASE_URL", "http://example.invalid:1234")
    monkeypatch.setenv("LOCAL_AGENT_DATA_DIR", "~/some-data")
    config = load_config(write_toml(tmp_path, ""))
    assert config.model.base_url == "http://example.invalid:1234"
    assert config.app.data_dir == Path.home() / "some-data"


def test_legacy_bchat_url_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_AGENT_BASE_URL", raising=False)
    monkeypatch.setenv("BCHAT_URL", "http://legacy.invalid:1")
    config = load_config(write_toml(tmp_path, ""))
    assert config.model.base_url == "http://legacy.invalid:1"


def test_missing_explicit_path_raises(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.toml")


def test_invalid_toml_raises(tmp_path):
    with pytest.raises(ConfigError):
        load_config(write_toml(tmp_path, "[model\nbase_url = 1"))


def test_wrong_type_raises(tmp_path):
    with pytest.raises(ConfigError):
        load_config(write_toml(tmp_path, "[agent]\nmax_steps = 'lots'\n"))


def test_int_not_accepted_as_bool(tmp_path):
    with pytest.raises(ConfigError):
        load_config(write_toml(tmp_path, "[sandbox]\nenabled = 1\n"))


def test_path_expansion(tmp_path):
    text = '[workspace]\ndefault_root = "~/Agents/wk"\nallowed_roots = ["relroot"]\n'
    config = load_config(write_toml(tmp_path, text))
    assert config.workspace.default_root == Path.home() / "Agents" / "wk"
    assert config.workspace.allowed_roots == [PROJECT_ROOT / "relroot"]


def test_unknown_section_reported(tmp_path):
    config = load_config(write_toml(tmp_path, "[bogus]\nx = 1\n"))
    assert config.unknown_sections == ["bogus"]
    assert any(i.field == "config" for i in validate_config(config))


def test_cross_section_sync(tmp_path):
    config = load_config(
        write_toml(tmp_path, '[permissions]\napproval_mode = "auto"\n')
    )
    assert config.agent.approval_mode == "auto"
    config = load_config(write_toml(tmp_path, ""))
    assert config.agent.max_context_tokens == config.app.max_context_tokens


def test_validate_flags_semantic_issues(tmp_path):
    text = """
[model]
base_url = "ftp://nope"
temperature = 9.0

[agent]
max_steps = 0
max_parallel_tools = 0

[permissions]
approval_mode = "weird"

[workspace]
allowed_roots = []
"""
    issues = validate_config(load_config(write_toml(tmp_path, text)))
    errored = {i.field for i in issues if i.severity == "error"}
    assert {
        "model.base_url",
        "model.temperature",
        "agent.max_steps",
        "agent.max_parallel_tools",
        "permissions.approval_mode",
        "workspace.allowed_roots",
    } <= errored


def test_skill_root_inside_workspace_warns(tmp_path):
    # Review #25: a skill root inside the workspace is agent-writable, so
    # validate_config must flag the skill-injection risk.
    ws = tmp_path / "ws"
    ws.mkdir()
    text = f"""
[workspace]
default_root = "{ws}"
allowed_roots = ["{ws}"]

[skills]
enabled = true
roots = ["{ws / 'skills'}"]
"""
    issues = validate_config(load_config(write_toml(tmp_path, text)))
    assert any(
        i.field == "skills.roots" and "skill injection" in i.message for i in issues
    )


def test_skill_root_outside_workspace_not_flagged(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    text = f"""
[workspace]
default_root = "{ws}"
allowed_roots = ["{ws}"]

[skills]
enabled = true
roots = ["{tmp_path / 'elsewhere'}"]
"""
    issues = validate_config(load_config(write_toml(tmp_path, text)))
    assert not any(
        i.field == "skills.roots" and "skill injection" in i.message for i in issues
    )

def test_terminal_enabled_without_sandbox_warns(tmp_path):
    # Review #45 + #46: run_command fails closed when [sandbox].enabled is
    # false, so tools.terminal = true can never actually run — warn about
    # the inconsistent combination instead of pretending it works.
    text = """
[tools]
terminal = true

[sandbox]
enabled = false
"""
    issues = validate_config(load_config(write_toml(tmp_path, text)))
    assert any(
        i.field == "tools.terminal" and i.severity == "warning" for i in issues
    )


def test_missing_skill_root_warns(tmp_path):
    # Review #45: a non-existent skill root is not fatal (discovery just
    # matches nothing there) but the user should know.
    text = f"""
[skills]
enabled = true
roots = ["{tmp_path / 'nope'}"]
"""
    issues = validate_config(load_config(write_toml(tmp_path, text)))
    assert any(
        i.field == "skills.roots" and "does not exist" in i.message for i in issues
    )


def test_local_agent_workspace_env_override(tmp_path, monkeypatch):
    # Review #48: LOCAL_AGENT_WORKSPACE overrides workspace.default_root.
    ws = tmp_path / "env-ws"
    monkeypatch.setenv("LOCAL_AGENT_WORKSPACE", str(ws))
    config = load_config(write_toml(tmp_path, ""))
    assert config.workspace.default_root == ws
