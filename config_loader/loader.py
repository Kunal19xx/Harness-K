"""TOML configuration loading and validation (spec §6.15, §12).

Precedence: documented defaults < ``config/settings.toml`` < environment
overrides (``LOCAL_AGENT_BASE_URL`` with legacy ``BCHAT_URL`` fallback,
``LOCAL_AGENT_WORKSPACE``, ``LOCAL_AGENT_DATA_DIR``).  Only TOML data is read;
no Python is evaluated and no expressions are interpreted.

Error policy: :func:`load_config` raises :class:`errors.ConfigError` only
for structural problems (unreadable/invalid TOML, wrong value types, a
missing explicitly requested file).  Semantic and range problems are
returned as actionable :class:`ConfigIssue` entries by
:func:`validate_config` so one bad value never hides the rest.
"""
from __future__ import annotations

import os
import tomllib
import types
import typing
from dataclasses import dataclass, field, fields
from pathlib import Path
from urllib.parse import urlparse

from agent.state import AgentConfig
from errors import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.toml"

ENV_BASE_URL = "LOCAL_AGENT_BASE_URL"
ENV_BASE_URL_LEGACY = "BCHAT_URL"
ENV_DATA_DIR = "LOCAL_AGENT_DATA_DIR"
ENV_WORKSPACE = "LOCAL_AGENT_WORKSPACE"

VALID_PROFILES = frozenset({"workspace", "workspace-network", "browser"})
VALID_MODES = frozenset({"chat", "agent"})
VALID_APPROVAL_MODES = frozenset({"ask", "auto"})
VALID_RISK_MODES = VALID_APPROVAL_MODES


@dataclass(slots=True)
class ModelConfig:
    base_url: str = "http://127.0.0.1:800"
    model: str = "qwen4-35b-a3b"
    temperature: float | None = 0.2
    request_timeout: float = 900.0


@dataclass(slots=True)
class AppSection:
    data_dir: Path = field(default_factory=lambda: _expand("~/.local/share/local-agent"))
    default_mode: str = "chat"
    max_context_tokens: int = 100_000


@dataclass(slots=True)
class WorkspaceConfig:
    default_root: Path = field(default_factory=lambda: _expand("~/Agents/workspace"))
    allowed_roots: list[Path] = field(
        default_factory=lambda: [_expand("~/Agents/workspace")]
    )


@dataclass(slots=True)
class SandboxConfig:
    enabled: bool = True
    default_profile: str = "workspace"
    network: bool = False
    require_bwrap: bool = True


@dataclass(slots=True)
class PermissionsConfig:
    approval_mode: str = "ask"
    allow_workspace_reads: bool = True
    ask_before_workspace_writes: bool = True
    ask_before_commands: bool = True
    deny_privilege_escalation: bool = True


@dataclass(slots=True)
class SkillsConfig:
    enabled: bool = True
    roots: list[Path] = field(
        default_factory=lambda: [
            _expand("~/.local/share/local-agent/skills"),
            _expand("./skills"),
        ]
    )
    auto_select: bool = False


@dataclass(slots=True)
class ToolsConfig:
    filesystem: bool = True
    terminal: bool = True
    browser: bool = False
    http: bool = False
    memory: bool = True


@dataclass(slots=True)
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    app: AppSection = field(default_factory=AppSection)
    agent: AgentConfig = field(default_factory=AgentConfig)
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    permissions: PermissionsConfig = field(default_factory=PermissionsConfig)
    skills: SkillsConfig = field(default_factory=SkillsConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    #: File the values were loaded from (None when pure defaults/env only).
    source_path: Path | None = None
    #: Top-level TOML sections not recognized by the loader.
    unknown_sections: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ConfigIssue:
    """One actionable configuration problem."""

    severity: str  # "error" | "warning"
    field: str
    message: str


def _expand(value: str | Path) -> Path:
    """Expand ``~`` and resolve relative paths against the project root."""
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return Path(os.path.normpath(p))


_HINTS: dict[type, dict[str, typing.Any]] = {}


def _hints(cls: type) -> dict[str, typing.Any]:
    if cls not in _HINTS:
        _HINTS[cls] = typing.get_type_hints(cls)
    return _HINTS[cls]


def _coerce(name: str, value: typing.Any, typ: typing.Any) -> typing.Any:
    """Coerce one TOML value to the declared field type, strictly."""
    if typ is Path:
        if not isinstance(value, (str, Path)):
            raise TypeError(f"expected a path string, got {type(value).__name__}")
        return _expand(str(value))
    origin = typing.get_origin(typ)
    if origin is list:
        (item_typ,) = typing.get_args(typ)
        if not isinstance(value, list):
            raise TypeError("expected a list")
        return [_coerce(name, v, item_typ) for v in value]
    if typ is bool:
        if not isinstance(value, bool):
            raise TypeError("expected a boolean (true/false)")
        return value
    if typ is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("expected an integer")
        return value
    if typ is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("expected a number")
        return float(value)
    if typ is str:
        if not isinstance(value, str):
            raise TypeError("expected a string")
        return value
    if isinstance(typ, types.UnionType) or origin is typing.Union:
        args = typing.get_args(typ)
        none_allowed = type(None) in args
        if value is None:
            if none_allowed:
                return None
            raise TypeError("expected a value, got null")
        concrete = [a for a in args if a is not type(None)]
        if len(concrete) == 1:
            return _coerce(name, value, concrete[0])
        raise TypeError("unsupported union type")
    raise TypeError(f"unsupported field type: {typ!r}")


def _sections(config: AppConfig) -> list[tuple[str, object]]:
    return [
        ("model", config.model),
        ("app", config.app),
        ("agent", config.agent),
        ("workspace", config.workspace),
        ("sandbox", config.sandbox),
        ("permissions", config.permissions),
        ("skills", config.skills),
        ("tools", config.tools),
    ]


_SECTION_NAMES = frozenset(name for name, _ in _sections(AppConfig()))


def _apply_section(raw: dict[str, typing.Any], name: str, target: object) -> None:
    section = raw.get(name, {})
    if not isinstance(section, dict):
        raise ConfigError(f"[{name}] must be a table")
    hints = _hints(type(target))
    for f in fields(target):
        if f.name not in section:
            continue
        try:
            value = _coerce(f.name, section[f.name], hints[f.name])
        except TypeError as exc:
            raise ConfigError(f"invalid value for [{name}].{f.name}: {exc}") from exc
        setattr(target, f.name, value)


def load_config(path: Path | None = None) -> AppConfig:
    """Load TOML configuration, merge documented defaults, and resolve paths.

    Supports environment overrides for the endpoint, workspace root, and
    data directory.
    Raises :class:`errors.ConfigError` for structural problems only.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw: dict[str, typing.Any] = {}
    found = cfg_path.exists()
    if found:
        try:
            raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ConfigError(
                f"cannot read config file: {cfg_path}", debug_detail=str(exc)
            ) from exc
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(
                f"invalid TOML in {cfg_path}", debug_detail=str(exc)
            ) from exc
        if not isinstance(raw, dict):
            raise ConfigError(f"config root must be a table: {cfg_path}")
    elif path is not None:
        raise ConfigError(f"config file not found: {cfg_path}")

    config = AppConfig(source_path=cfg_path if found else None)
    for name, target in _sections(config):
        _apply_section(raw, name, target)
    config.unknown_sections = sorted(k for k in raw if k not in _SECTION_NAMES)

    # Environment overrides (endpoint, workspace root, data directory).
    env_url = os.environ.get(ENV_BASE_URL) or os.environ.get(ENV_BASE_URL_LEGACY)
    if env_url and env_url.strip():
        config.model.base_url = env_url.strip()
    env_ws = os.environ.get(ENV_WORKSPACE)
    if env_ws and env_ws.strip():
        config.workspace.default_root = _expand(env_ws)
    env_dir = os.environ.get(ENV_DATA_DIR)
    if env_dir and env_dir.strip():
        config.app.data_dir = _expand(env_dir)

    # Cross-section sync: [permissions] owns the approval mode; the agent
    # context budget falls back to [app].max_context_tokens when unset.
    config.agent.approval_mode = config.permissions.approval_mode
    if config.agent.max_context_tokens is None:
        config.agent.max_context_tokens = config.app.max_context_tokens
    return config


def validate_config(config: AppConfig) -> list[ConfigIssue]:
    """Validate endpoint URLs, limits, roots, tools, skills, and sandbox.

    Returns actionable issues; error-severity issues must prevent the
    affected capability from starting.
    """
    issues: list[ConfigIssue] = []

    def err(f: str, m: str) -> None:
        issues.append(ConfigIssue("error", f, m))

    def warn(f: str, m: str) -> None:
        issues.append(ConfigIssue("warning", f, m))

    m = config.model
    parsed = urlparse(m.base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        err("model.base_url", "must be an http(s) URL with a host")
    if not m.model.strip():
        err("model.model", "must be a non-empty model id")
    if m.temperature is not None and not (0.0 <= m.temperature <= 2.0):
        err("model.temperature", "must be between 0 and 2 (or null for server default)")
    if m.request_timeout <= 0:
        err("model.request_timeout", "must be positive")

    a = config.app
    if a.default_mode not in VALID_MODES:
        err("app.default_mode", f"must be one of: {', '.join(sorted(VALID_MODES))}")
    if a.max_context_tokens <= 0:
        err("app.max_context_tokens", "must be positive")

    ag = config.agent
    if ag.max_steps <= 0:
        err("agent.max_steps", "must be positive")
    if ag.max_tool_calls <= 0:
        err("agent.max_tool_calls", "must be positive")
    if ag.max_parallel_tools < 1:
        err("agent.max_parallel_tools", "must be at least 1")
    if ag.tool_timeout_seconds <= 0:
        err("agent.tool_timeout_seconds", "must be positive")
    if ag.max_tool_output_chars <= 0:
        err("agent.max_tool_output_chars", "must be positive")
    if ag.max_aggregate_tool_output_chars < ag.max_tool_output_chars:
        err(
            "agent.max_aggregate_tool_output_chars",
            "must be at least agent.max_tool_output_chars",
        )
    if ag.approval_mode not in VALID_APPROVAL_MODES:
        err("permissions.approval_mode", f"must be one of: {', '.join(sorted(VALID_APPROVAL_MODES))}")
    if ag.max_context_tokens is not None and ag.max_context_tokens <= 0:
        err("agent.max_context_tokens", "must be positive when set")

    w = config.workspace
    if not w.allowed_roots:
        err("workspace.allowed_roots", "at least one authorized root is required")
    for root in w.allowed_roots:
        if not root.exists():
            warn("workspace.allowed_roots", f"root does not exist yet: {root}")
    if w.default_root not in w.allowed_roots:
        warn("workspace.default_root", "default root is not listed in allowed_roots")

    t = config.tools
    s = config.sandbox
    # Review #45: the terminal tool honors [sandbox].enabled (review #46):
    # with the sandbox off, run_command fails closed, so a terminal tool
    # that is "enabled" in [tools] can never actually run.
    if t.terminal and not s.enabled:
        warn(
            "tools.terminal",
            "terminal tool is enabled but [sandbox].enabled is false; "
            "run_command will be denied (there is no host fallback)",
        )
    if s.default_profile not in VALID_PROFILES:
        err("sandbox.default_profile", f"must be one of: {', '.join(sorted(VALID_PROFILES))}")
    if s.network and s.default_profile == "workspace":
        warn(
            "sandbox.network",
            "network=true with the workspace profile: a network namespace is "
            "not egress filtering; prefer the workspace-network profile with "
            "an explicit destination policy",
        )

    sk = config.skills
    if sk.enabled and not sk.roots:
        err("skills.roots", "at least one skill root is required when skills are enabled")
    # Review #45: a missing skill root is not fatal (skills degrade to no
    # matches) but the user should know nothing will be discovered there.
    if sk.enabled:
        for root in sk.roots:
            if not root.exists():
                warn("skills.roots", f"skill root does not exist: {root}")
    # Security (review #25): a skill root inside the workspace is agent-writable,
    # so workspace file writes could plant or alter skills that are later loaded
    # into the system prompt (skill injection).  Skill roots must live outside
    # every workspace root.
    resolved_workspace_roots: list[tuple[Path, Path]] = []
    for wroot in w.allowed_roots:
        try:
            resolved_workspace_roots.append((wroot, wroot.resolve()))
        except (OSError, RuntimeError):
            resolved_workspace_roots.append((wroot, wroot))
    for root in sk.roots:
        try:
            resolved_root = root.resolve()
        except (OSError, RuntimeError):
            resolved_root = root
        for wroot, resolved_wroot in resolved_workspace_roots:
            try:
                resolved_root.relative_to(resolved_wroot)
            except ValueError:
                continue
            warn(
                "skills.roots",
                f"skill root {root} is inside workspace root {wroot}; workspace "
                "writes could plant or alter skills (skill injection)",
            )
            break

    for name in config.unknown_sections:
        warn("config", f"unknown section [{name}] ignored")

    return issues