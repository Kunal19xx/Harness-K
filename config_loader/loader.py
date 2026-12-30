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

VALID_PROFILES = frozenset(
    {"workspace", "workspace-network", "workspace-python", "workspace-gpu", "browser"}
)
VALID_MODES = frozenset({"chat", "agent"})
VALID_APPROVAL_MODES = frozenset({"ask", "auto"})
VALID_RISK_MODES = VALID_APPROVAL_MODES

#: H-07: path components the write tools must never touch — locations where
#: a planted file gets executed on the host later (git hooks/config, editor
#: task runners, shell rc files, SSH material).  Configurable via
#: ``[workspace].write_denylist`` so the user can relax it; an empty list
#: disables the check.  The same list applies to extra write roots (§6).
DEFAULT_WRITE_DENYLIST: tuple[str, ...] = (
    ".git", ".hg", ".svn", ".vscode", ".idea",
    ".envrc", ".bashrc", ".zshrc", ".profile", ".gitconfig", ".ssh",
)


@dataclass(slots=True)
class ModelConfig:
    base_url: str = "http://127.0.0.1:8080"
    model: str = "qwen4-35b-a3b"
    temperature: float | None = 0.8
    request_timeout: float = 900.0


@dataclass(slots=True)
class AppSection:
    data_dir: Path = field(default_factory=lambda: _expand("~/.local/share/local-agent"))
    default_mode: str = "chat"
    # 256K (2^18) history budget.
    max_context_tokens: int = 262_144


@dataclass(slots=True)
class WorkspaceConfig:
    default_root: Path = field(default_factory=lambda: _expand("~/Agents/workspace"))
    # M-07: the former ``allowed_roots`` knob was removed — it was never
    # enforced (paths were resolved against ``default_root`` only) and §6
    # replaced it: ``default_root`` plus the read/write roots below are the
    # authorization basis.
    # §6: extra directories for the file tools.  read_roots are readable by
    # the read tools (and read-only visible in the sandbox); write_roots are
    # writable by the write tools.  The primary workspace (default_root) stays
    # the default root for relative paths and the only sandbox working dir.
    read_roots: list[Path] = field(default_factory=list)
    write_roots: list[Path] = field(default_factory=list)
    # H-07: single path-component names that block writes anywhere in the
    # resolved path (see DEFAULT_WRITE_DENYLIST).
    write_denylist: list[str] = field(
        default_factory=lambda: list(DEFAULT_WRITE_DENYLIST)
    )


@dataclass(slots=True)
class SandboxConfig:
    enabled: bool = True
    default_profile: str = "workspace"
    network: bool = False
    # M-07: the former ``require_bwrap`` knob was removed — the terminal
    # tool already fails closed on every call when bwrap is missing (there
    # is no host fallback), so a severity-only knob was dead weight.
    # §6: bind write_roots into the sandbox read-write (same absolute path).
    # Default false: the file tools can write extra roots, but run_command
    # cannot unless the user explicitly asks for it.
    bind_write_roots: bool = False
    # §7: allow the workspace-python / workspace-gpu profiles (torch/CUDA
    # workloads: no RLIMIT_AS, higher nproc/nofile caps, sandbox-local
    # caches, longer default timeout).  Default false: the extra profiles
    # stay out of the runtime allowlist until the user asks for them.
    python_profile: bool = False
    # Directories bound read-only into the sandbox at the same absolute
    # path *and* prepended to its PATH (the user venv's ``bin/``, a
    # toolchain's ``bin/``).  Harness-provided via configuration, never
    # model-controlled; applies to workspace-writable profiles only.
    # Default empty: the sandbox PATH is the host PATH alone.
    path_roots: list[Path] = field(default_factory=list)
    # Same treatment for ``LD_LIBRARY_PATH``: library directories (CUDA
    # toolkit, oneAPI) that the host exports but the sandbox's
    # ``--clearenv`` would otherwise drop.  Default empty.
    ld_roots: list[Path] = field(default_factory=list)
    # H-07 (sandbox side): bind <workspace>/.git/hooks and
    # <workspace>/.git/config read-only INSIDE the sandbox over the
    # writable workspace bind, so sandboxed commands cannot plant git
    # hooks or rewrite git config (mirrors the file tools' write
    # deny list).  Default true; set false only if a workload
    # legitimately needs to write those paths from run_command.
    protect_git: bool = True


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
    # M-11: skill names pre-selected at startup (the /skills toggles then
    # adjust this list in memory).  Unknown names degrade to a logged
    # diagnostic at turn time, never a failure.
    default_enabled: list[str] = field(default_factory=list)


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
    # M-07: allowed_roots is gone; default_root is the primary workspace.
    if not w.default_root.exists():
        warn("workspace.default_root", f"root does not exist yet: {w.default_root}")
    # H-07: deny-list entries are single path-component names, not paths.
    for entry in w.write_denylist:
        if (
            not isinstance(entry, str)
            or not entry
            or entry in (".", "..")
            or "/" in entry
            or "\\" in entry
        ):
            err(
                "workspace.write_denylist",
                f"entries must be non-empty path component names without "
                f"separators: {entry!r}",
            )

    # §6.3 step 2: extra read/write roots.  A root may never be `/`, `$HOME`,
    # or a parent of the data directory, a skill root, or the sensitive
    # home locations below.  Write roots additionally may not contain or
    # equal a skill root, and may not live inside /usr, /etc, /boot or /opt
    # (read roots may: read-only access to /usr is fine, §7.2).
    home = Path.home()
    sensitive_parents: list[Path] = [config.app.data_dir]
    for rel in (".ssh", ".gnupg", ".config", ".local/share/local-agent"):
        sensitive_parents.append(home / rel)
    for root in config.skills.roots:
        sensitive_parents.append(root)

    def _resolved(root: Path) -> Path:
        try:
            return root.resolve()
        except (OSError, RuntimeError):
            return root

    def _check_root(field_name: str, root: Path, *, writable: bool) -> None:
        if not root.exists():
            warn(field_name, f"root does not exist yet: {root}")
        # The rules below are lexical (resolve() works on missing paths).
        resolved = _resolved(root)
        if resolved == Path("/"):
            err(field_name, f"root must not be /: {root}")
            return
        if resolved == _resolved(home):
            err(field_name, f"root must not be $HOME: {root}")
            return
        for sensitive in sensitive_parents:
            s_resolved = _resolved(sensitive)
            if resolved == s_resolved or resolved in s_resolved.parents:
                err(
                    field_name,
                    f"root must not contain {sensitive}: {root}",
                )
                return
        if writable:
            for skill_root in config.skills.roots:
                skill_resolved = _resolved(skill_root)
                if resolved == skill_resolved or resolved in skill_resolved.parents:
                    err(
                        field_name,
                        f"write root must not contain skill root {skill_root}: {root}",
                    )
                    return
            for guarded in ("/usr", "/etc", "/boot", "/opt"):
                guard = Path(guarded)
                # "inside" means the guard is an ancestor of the root.
                if resolved == guard or guard in resolved.parents:
                    err(
                        field_name,
                        f"write root must not be inside {guarded}: {root}",
                    )
                    return

    for root in w.read_roots:
        _check_root("workspace.read_roots", root, writable=False)
    for root in w.write_roots:
        _check_root("workspace.write_roots", root, writable=True)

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
    # M-07: warn when the default profile can never pass the runtime
    # allowlist — run_command would be denied on every call.
    if s.default_profile == "browser":
        warn(
            "sandbox.default_profile",
            "the browser profile is never in the runtime allowlist; "
            "run_command will be denied with this default profile",
        )
    elif s.default_profile == "workspace-network" and not s.network:
        warn(
            "sandbox.default_profile",
            "workspace-network is not in the runtime allowlist unless "
            "[sandbox].network is true; run_command will be denied with "
            "this default profile",
        )
    elif s.default_profile in ("workspace-python", "workspace-gpu") and not s.python_profile:
        warn(
            "sandbox.default_profile",
            "the python-family profile is not in the runtime allowlist "
            "unless [sandbox].python_profile is true; run_command will be "
            "denied with this default profile",
        )
    # [sandbox].path_roots / [sandbox].ld_roots: PATH/visibility helpers
    # for the sandbox shell.  Light validation only (they are bind+env
    # entries, not file-tool roots): never / or $HOME, and warn when a
    # root does not exist yet.
    home_resolved = _resolved(Path.home())
    for key in ("path_roots", "ld_roots"):
        for root in getattr(s, key):
            resolved = _resolved(root)
            if resolved == Path("/"):
                err(f"sandbox.{key}", f"root must not be /: {root}")
            elif resolved == home_resolved:
                err(f"sandbox.{key}", f"root must not be $HOME: {root}")
            elif not root.exists():
                warn(f"sandbox.{key}", f"root does not exist yet: {root}")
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
    # M-11: default_enabled entries are skill names, never empty.
    for entry in sk.default_enabled:
        if not isinstance(entry, str) or not entry.strip():
            err(
                "skills.default_enabled",
                f"entries must be non-empty skill names: {entry!r}",
            )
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
    # M-07: every authorized root (primary workspace plus the §6 extras).
    for wroot in [w.default_root, *w.read_roots, *w.write_roots]:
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