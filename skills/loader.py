"""On-demand skill loading (spec §6.11).

``load_skill`` resolves one skill by name across the configured roots and
loads its instruction document with a strict size bound.  Safety rules
enforced here:

- instruction files must resolve **beneath the skill root** (symlink
  escapes are rejected),
- content is never executed or imported,
- a skill's ``tools`` list is advisory metadata only — loading a skill
  never grants or enables tools (spec rule 12, §6.11).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

from agent.prompts import SkillContext
from skills.discovery import discover_skills
from skills.manifest import DEFAULT_MAX_INSTRUCTION_CHARS, SkillManifest

logger = logging.getLogger(__name__)

TRUNCATION_MARKER = "\n[instructions truncated]"


class SkillLoadError(RuntimeError):
    """A requested skill cannot be loaded (missing, disabled, or unsafe)."""


def _find_manifest(name: str, roots: Sequence[Path]) -> SkillManifest | None:
    for manifest in discover_skills(roots):
        if manifest.name == name:
            return manifest
    return None


def load_skill(
    name: str, roots: Sequence[Path], max_chars: int = DEFAULT_MAX_INSTRUCTION_CHARS
) -> SkillContext:
    """Load one skill's instructions and metadata (spec §6.11).

    Raises :class:`SkillLoadError` when the skill is unknown, disabled,
    unreadable, or its instruction path escapes the skill root.
    """
    manifest = _find_manifest(name, roots)
    if manifest is None:
        raise SkillLoadError(f"skill not found: {name!r}")
    return _load_manifest(manifest, max_chars=max_chars)


def _load_manifest(
    manifest: SkillManifest, *, max_chars: int = DEFAULT_MAX_INSTRUCTION_CHARS
) -> SkillContext:
    """Load one already-discovered manifest (L-04: discovery is done once
    by the caller, not per skill)."""
    name = manifest.name
    if not manifest.enabled:
        raise SkillLoadError(f"skill {name!r} is disabled in its manifest")

    limit = min(max_chars, manifest.max_instruction_chars)
    instruction_path = manifest.instruction_path
    resolved = instruction_path.resolve()
    if not resolved.is_relative_to(manifest.path.resolve()):
        raise SkillLoadError(
            f"skill {name!r}: instruction file escapes the skill root: {instruction_path}"
        )
    try:
        text = instruction_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise SkillLoadError(f"skill {name!r}: cannot read instructions: {exc}") from exc

    if len(text) > limit:
        text = text[:limit] + TRUNCATION_MARKER

    return SkillContext(
        name=manifest.name,
        instructions=text,
        version=manifest.version,
        description=manifest.description,
        suggested_tools=manifest.tools,
        path=manifest.path,
    )


def load_selected_skills(
    names: Sequence[str],
    roots: Sequence[Path],
    max_chars: int = DEFAULT_MAX_INSTRUCTION_CHARS,
    manifests: Sequence[SkillManifest] | None = None,
) -> tuple[list[SkillContext], list[str]]:
    """Load several skills by name; failures become diagnostics.

    Returns ``(contexts, diagnostics)`` — one diagnostic string per skill
    that could not be loaded.  Used by the agent loop so a broken or
    missing selection degrades gracefully instead of failing the turn.

    L-04: discovery runs **once per call** (one agent turn) instead of
    once per skill.  When the caller already discovered the manifests
    (e.g. for auto-select ranking), pass them as ``manifests``; earlier
    roots win on name collisions, matching :func:`_find_manifest`'s order.
    """
    if manifests is None:
        manifests = discover_skills(roots)
    by_name: dict[str, SkillManifest] = {}
    for manifest in manifests:
        by_name.setdefault(manifest.name, manifest)  # first root wins
    contexts: list[SkillContext] = []
    diagnostics: list[str] = []
    for name in names:
        try:
            manifest = by_name.get(name)
            if manifest is None:
                raise SkillLoadError(f"skill not found: {name!r}")
            contexts.append(_load_manifest(manifest, max_chars=max_chars))
        except SkillLoadError as exc:
            diagnostics.append(str(exc))
            logger.warning("skill load failed: %s", exc)
    return contexts, diagnostics