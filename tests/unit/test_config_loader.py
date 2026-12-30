"""Unit tests for config_loader.loader (spec §6.15, §12)."""
from __future__ import annotations

from pathlib import Path

import pytest

from config_loader.loader import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_WRITE_DENYLIST,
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
    assert config.sandbox.python_profile is False
    assert config.unknown_sections == []
    assert validate_config(config) == [] or all(
        i.severity == "warning" for i in validate_config(config)
    )


def test_empty_file_gives_documented_defaults(tmp_path):
    config = load_config(write_toml(tmp_path, ""))
    assert config.model.base_url == "http://127.0.0.1:8080"
    assert config.model.model == "qwen4-35b-a3b"
    assert config.model.temperature == 0.8
    assert config.model.request_timeout == 900.0
    assert config.app.default_mode == "chat"
    assert config.app.max_context_tokens == 262_144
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
    # H-07: the write deny list ships with the built-in default.
    assert config.workspace.write_denylist == list(DEFAULT_WRITE_DENYLIST)
    # M-11: no skills are pre-selected by default.
    assert config.skills.default_enabled == []


def test_skills_default_enabled(tmp_path):
    # M-11: [skills].default_enabled pre-selects skills at startup; the
    # /skills toggles then adjust the in-memory list.
    text = """
[skills]
default_enabled = ["bash-usage", "code-review"]
"""
    config = load_config(write_toml(tmp_path, text))
    assert config.skills.default_enabled == ["bash-usage", "code-review"]
    assert not [i for i in validate_config(config) if i.severity == "error"]

    # Blank entries are config errors (malformed lists fail closed).
    bad = """
[skills]
default_enabled = ["ok", "  "]
"""
    config = load_config(write_toml(tmp_path, bad))
    assert any(
        i.field == "skills.default_enabled" and i.severity == "error"
        for i in validate_config(config)
    )

    # A bare string is not a list.
    with pytest.raises(ConfigError):
        load_config(
            write_toml(tmp_path, '[skills]\ndefault_enabled = "bash-usage"\n')
        )


def test_write_denylist_override_and_relaxation(tmp_path):
    # H-07: the deny list is a config key; the user can relax it and an
    # empty list disables the check entirely.
    text = """
[workspace]
write_denylist = [".git", "build"]
"""
    config = load_config(write_toml(tmp_path, text))
    assert config.workspace.write_denylist == [".git", "build"]
    assert not [i for i in validate_config(config) if i.severity == "error"]

    empty = """
[workspace]
write_denylist = []
"""
    config = load_config(write_toml(tmp_path, empty))
    assert config.workspace.write_denylist == []
    assert not [i for i in validate_config(config) if i.severity == "error"]


def test_extra_root_lists_defaults(tmp_path):
    # §6: read_roots / write_roots default to empty; bind_write_roots is off.
    # §7: the python-family profiles stay disabled by default.
    config = load_config(write_toml(tmp_path, ""))
    assert config.workspace.read_roots == []
    assert config.workspace.write_roots == []
    assert config.sandbox.bind_write_roots is False
    assert config.sandbox.python_profile is False
    assert config.sandbox.path_roots == []
    assert config.sandbox.ld_roots == []
    # H-07: git-hook/config protection inside the sandbox is on by default.
    assert config.sandbox.protect_git is True

    off = """
[sandbox]
protect_git = false
"""
    config = load_config(write_toml(tmp_path, off))
    assert config.sandbox.protect_git is False
    assert not [i for i in validate_config(config) if i.severity == "error"]


def test_sandbox_path_roots_parsing_and_validation(tmp_path):
    # [sandbox].path_roots / [sandbox].ld_roots: absolute directories bound
    # read-only into the sandbox and prepended to PATH / LD_LIBRARY_PATH.
    # Light validation: never / or $HOME; a missing root warns instead of
    # failing.
    good = tmp_path / "venv" / "bin"
    good.mkdir(parents=True)
    lib = tmp_path / "cuda" / "lib"
    lib.mkdir(parents=True)
    config = load_config(
        write_toml(
            tmp_path,
            f'\n[sandbox]\npath_roots = ["{good}"]\nld_roots = ["{lib}"]\n',
        )
    )
    assert config.sandbox.path_roots == [good]
    assert config.sandbox.ld_roots == [lib]
    assert not [
        i for i in validate_config(config)
        if i.field in ("sandbox.path_roots", "sandbox.ld_roots")
    ]

    # Reject / and $HOME outright (for both knobs).
    for key in ("path_roots", "ld_roots"):
        for bad_root in ("/", str(Path.home())):
            config = load_config(
                write_toml(
                    tmp_path,
                    f'\n[sandbox]\n{key} = ["{bad_root}"]\n',
                )
            )
            issues = [
                i for i in validate_config(config)
                if i.field == f"sandbox.{key}" and i.severity == "error"
            ]
            assert issues, f"expected an error for {key} {bad_root!r}"

    # A missing root is a warning, not an error.
    config = load_config(
        write_toml(
            tmp_path,
            f'\n[sandbox]\npath_roots = ["{tmp_path / "nope"}"]\n',
        )
    )
    issues = [
        i for i in validate_config(config)
        if i.field == "sandbox.path_roots" and i.severity == "warning"
    ]
    assert issues


def test_python_profile_toggle(tmp_path):
    # §7: [sandbox].python_profile is a strict boolean config key.
    text = """
[sandbox]
python_profile = true
"""
    config = load_config(write_toml(tmp_path, text))
    assert config.sandbox.python_profile is True
    assert not [i for i in validate_config(config) if i.severity == "error"]

    bad = """
[sandbox]
python_profile = 1
"""
    with pytest.raises(ConfigError):
        load_config(write_toml(tmp_path, bad))


def test_extra_roots_validation(tmp_path, monkeypatch):
    # §6.3 step 2: a root may not be / or $HOME or contain sensitive
    # locations; write roots may not contain skill roots nor live inside
    # /usr, /etc, /boot, /opt (read roots may).
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    skills = tmp_path / "skills"
    skills.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)

    def load(text: str):
        return load_config(write_toml(tmp_path, text))

    def errored(config) -> set[str]:
        return {i.field for i in validate_config(config) if i.severity == "error"}

    # $HOME and / are rejected for both lists.
    assert "workspace.read_roots" in errored(load(f'[workspace]\nread_roots = ["{home}"]'))
    assert "workspace.write_roots" in errored(load(f'[workspace]\nwrite_roots = ["{home}"]'))
    assert "workspace.read_roots" in errored(load('[workspace]\nread_roots = ["/"]'))

    # A root containing ~/.ssh (or the data dir, or a skill root) is rejected.
    assert "workspace.read_roots" in errored(load(f'[workspace]\nread_roots = ["{tmp_path}"]'))
    assert "workspace.write_roots" in errored(
        load(f'[workspace]\nwrite_roots = ["{tmp_path}"]\n\n[skills]\nroots = ["{skills}"]')
    )

    # Write roots inside /usr, /etc, /boot or /opt are hard errors; read
    # roots inside /usr are fine (§7.2).
    for guard in ("/usr/lib", "/etc", "/boot", "/opt"):
        assert "workspace.write_roots" in errored(
            load(f'[workspace]\nwrite_roots = ["{guard}"]')
        ), guard
    assert "workspace.read_roots" not in errored(load('[workspace]\nread_roots = ["/usr/lib"]'))

    # A missing root is a warning, not an error.
    missing = tmp_path / "not-there"
    config = load(f'[workspace]\nread_roots = ["{missing}"]')
    issues = validate_config(config)
    assert "workspace.read_roots" not in {i.field for i in issues if i.severity == "error"}
    assert any(
        i.field == "workspace.read_roots" and i.severity == "warning" for i in issues
    )

    # A plain existing directory is valid for both lists.
    data = tmp_path / "data"
    data.mkdir()
    config = load(f'[workspace]\nread_roots = ["{data}"]\nwrite_roots = ["{data}"]')
    assert not [i for i in validate_config(config) if i.severity == "error"]


def test_write_denylist_rejects_path_like_entries(tmp_path):
    # H-07: entries are single path-component names, not paths.
    text = """
[workspace]
write_denylist = ["a/b", "..", ""]
"""
    issues = validate_config(load_config(write_toml(tmp_path, text)))
    errored = {i.field for i in issues if i.severity == "error"}
    assert "workspace.write_denylist" in errored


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
    # M-07: allowed_roots is gone; relative §6 roots still resolve against
    # the project root.
    text = '[workspace]\ndefault_root = "~/Agents/wk"\nread_roots = ["relroot"]\n'
    config = load_config(write_toml(tmp_path, text))
    assert config.workspace.default_root == Path.home() / "Agents" / "wk"
    assert config.workspace.read_roots == [PROJECT_ROOT / "relroot"]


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
"""
    issues = validate_config(load_config(write_toml(tmp_path, text)))
    errored = {i.field for i in issues if i.severity == "error"}
    assert {
        "model.base_url",
        "model.temperature",
        "agent.max_steps",
        "agent.max_parallel_tools",
        "permissions.approval_mode",
    } <= errored


def test_skill_root_inside_workspace_warns(tmp_path):
    # Review #25: a skill root inside the workspace is agent-writable, so
    # validate_config must flag the skill-injection risk.
    ws = tmp_path / "ws"
    ws.mkdir()
    text = f"""
[workspace]
default_root = "{ws}"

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


def test_default_profile_allowlist_warnings(tmp_path):
    # M-07: a default profile that can never pass the runtime allowlist is
    # warned about instead of silently denying every run_command.
    def warnings_for(sandbox_toml: str):
        config = load_config(write_toml(tmp_path, f"[sandbox]\n{sandbox_toml}"))
        return [
            i for i in validate_config(config)
            if i.field == "sandbox.default_profile" and i.severity == "warning"
        ]

    assert warnings_for('default_profile = "workspace-network"\n')
    assert warnings_for('default_profile = "workspace-python"\n')
    assert warnings_for('default_profile = "workspace-gpu"\n')
    assert warnings_for('default_profile = "browser"\n')
    # Consistent combinations produce no warning.
    assert not warnings_for('default_profile = "workspace"\n')
    assert not warnings_for(
        'default_profile = "workspace-network"\nnetwork = true\n'
    )
    assert not warnings_for(
        'default_profile = "workspace-python"\npython_profile = true\n'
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
