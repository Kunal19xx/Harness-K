"""L-07: main.py CLI flags (--help, --workspace, --version)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

import main as main_mod
from errors import HarnessError


@pytest.fixture()
def _no_workspace_env(monkeypatch):
    monkeypatch.delenv("LOCAL_AGENT_WORKSPACE", raising=False)


def test_help_flag_lists_options(capsys, _no_workspace_env):
    with pytest.raises(SystemExit) as excinfo:
        main_mod.main(["--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "--workspace" in out
    assert "--version" in out
    assert "SETTINGS" in out


def test_version_flag(capsys, _no_workspace_env):
    with pytest.raises(SystemExit) as excinfo:
        main_mod.main(["--version"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    # Version comes from pyproject.toml when the package is not installed.
    assert "0.1.0" in out


def test_positional_config_still_works(tmp_path, monkeypatch, _no_workspace_env):
    seen: dict = {}

    async def fake_create(config_path):
        seen["config"] = config_path
        raise HarnessError("stop before the TUI")

    monkeypatch.setattr(main_mod, "create_application", fake_create)
    cfg = tmp_path / "settings.toml"
    code = main_mod.main([str(cfg)])
    assert code == 2
    assert seen["config"] == cfg


def test_no_args_means_default_config(monkeypatch, _no_workspace_env):
    seen: dict = {}

    async def fake_create(config_path):
        seen["config"] = config_path
        raise HarnessError("stop before the TUI")

    monkeypatch.setattr(main_mod, "create_application", fake_create)
    assert main_mod.main([]) == 2
    assert seen["config"] is None


def test_workspace_flag_sets_env_and_wins(tmp_path, monkeypatch, _no_workspace_env):
    seen: dict = {}

    async def fake_create(config_path):
        seen["ws"] = os.environ.get("LOCAL_AGENT_WORKSPACE")
        raise HarnessError("stop before the TUI")

    monkeypatch.setattr(main_mod, "create_application", fake_create)
    monkeypatch.setenv("LOCAL_AGENT_WORKSPACE", "/from/env")
    ws = tmp_path / "ws"
    ws.mkdir()
    assert main_mod.main(["--workspace", str(ws)]) == 2
    assert seen["ws"] == str(ws)  # the flag wins over the env var


def test_unknown_flag_errors(_no_workspace_env):
    with pytest.raises(SystemExit) as excinfo:
        main_mod.main(["--bogus"])
    assert excinfo.value.code == 2