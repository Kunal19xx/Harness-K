"""Skill manifest parsing and validation (spec §6.11).

A skill is an instruction bundle, not an executable plugin: the manifest
declares metadata and a relative path to a Markdown instruction document.
Discovery reads manifest metadata only; nothing here executes, imports, or
loads instruction bodies.

Manifest format (``SKILL.toml`` inside ``skills/<name>/``)::

    name = "code-review"
    version = "1.0.0"
    description = "Review code changes for bugs and clarity."
    entry_instruction = "instructions.md"
    tools = ["read_file", "search_files"]   # suggestions only; the user
                                            # must enable them
    tags = ["code", "review"]
    enabled = true
    max_instruction_chars = 8000

Strict mode: unknown fields are rejected, as are path traversal in
``entry_instruction`` and malformed tool references.
"""
from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

MANIFEST_FILENAME = "SKILL.toml"

#: Skill names are slugs: lowercase, digits, '-', starting alphanumeric.
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
#: Tool references must look like registered tool names (see §6.5).
_TOOL_RE = re.compile(r"^[a-z][a-z0-9_]*$")

DEFAULT_MAX_INSTRUCTION_CHARS = 20_000
HARD_MAX_INSTRUCTION_CHARS = 200_000

_KNOWN_FIELDS = frozenset(
    {
        "name",
        "version",
        "description",
        "entry_instruction",
        "tools",
        "tags",
        "enabled",
        "max_instruction_chars",
    }
)


class ManifestError(ValueError):
    """A SKILL.toml is missing, malformed, or violates the strict schema."""


@dataclass(frozen=True, slots=True)
class SkillManifest:
    """Validated metadata for one discovered skill."""

    name: str
    version: str
    description: str
    entry_instruction: str
    tools: tuple[str, ...]
    tags: tuple[str, ...]
    enabled: bool
    max_instruction_chars: int
    #: Directory containing SKILL.toml.
    path: Path
    #: Configured root this skill was discovered under (precedence order).
    root: Path

    @property
    def instruction_path(self) -> Path:
        return self.path / self.entry_instruction


def _require_str(data: dict, key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{key}: required non-empty string")
    return value.strip()


def _string_list(data: dict, key: str) -> tuple[str, ...]:
    value = data.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ManifestError(f"{key}: must be a list of strings")
    items = tuple(v.strip() for v in value)
    if any(not v for v in items):
        raise ManifestError(f"{key}: entries must be non-empty strings")
    return items


def _validate_entry_instruction(data: dict, skill_dir: Path) -> str:
    entry = _require_str(data, "entry_instruction")
    pure = PurePosixPath(entry)
    if pure.is_absolute() or entry.startswith("/"):
        raise ManifestError(f"entry_instruction: must be a relative path, got {entry!r}")
    if ".." in pure.parts:
        raise ManifestError(f"entry_instruction: path traversal is not allowed: {entry!r}")
    target = (skill_dir / entry).resolve()
    if not target.is_relative_to(skill_dir.resolve()):
        raise ManifestError(f"entry_instruction: escapes the skill directory: {entry!r}")
    if not target.is_file():
        raise ManifestError(f"entry_instruction: file not found: {entry!r}")
    return entry


def validate_skill_manifest(path: Path) -> SkillManifest:
    """Parse and validate one ``SKILL.toml`` (spec §6.11).

    ``path`` points at the manifest file itself.  Raises
    :class:`ManifestError` for anything invalid; the message describes the
    problem for the discovery diagnostic.
    """
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ManifestError(f"cannot read {path}: {exc}") from exc
    try:
        data = tomllib.loads(raw.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ManifestError(f"invalid TOML: {exc}") from exc
    if not isinstance(data, dict):
        raise ManifestError("manifest must be a TOML table")

    unknown = sorted(set(data) - _KNOWN_FIELDS)
    if unknown:
        raise ManifestError(f"unknown field(s): {', '.join(unknown)}")

    skill_dir = path.parent
    name = _require_str(data, "name")
    if not _NAME_RE.match(name):
        raise ManifestError(
            f"name: must match {_NAME_RE.pattern} (got {name!r})"
        )
    version = _require_str(data, "version")
    description = _require_str(data, "description")
    entry = _validate_entry_instruction(data, skill_dir)

    tools = _string_list(data, "tools")
    for tool in tools:
        if not _TOOL_RE.match(tool):
            raise ManifestError(f"tools: invalid tool reference {tool!r}")
    if len(set(tools)) != len(tools):
        raise ManifestError("tools: duplicate entries")

    tags = _string_list(data, "tags")

    enabled = data.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ManifestError("enabled: must be a boolean")

    max_chars = data.get("max_instruction_chars", DEFAULT_MAX_INSTRUCTION_CHARS)
    if not isinstance(max_chars, int) or isinstance(max_chars, bool):
        raise ManifestError("max_instruction_chars: must be an integer")
    if not 1 <= max_chars <= HARD_MAX_INSTRUCTION_CHARS:
        raise ManifestError(
            f"max_instruction_chars: must be between 1 and {HARD_MAX_INSTRUCTION_CHARS}"
        )

    return SkillManifest(
        name=name,
        version=version,
        description=description,
        entry_instruction=entry,
        tools=tools,
        tags=tags,
        enabled=enabled,
        max_instruction_chars=max_chars,
        path=skill_dir,
        root=skill_dir.parent,
    )