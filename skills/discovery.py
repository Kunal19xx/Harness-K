"""Skill discovery and lexical ranking (spec §6.11).

Discovery reads manifest metadata only — it never executes files, imports
Python modules, or loads instruction documents.  Invalid skills are
ignored with a logged diagnostic.

Precedence: roots are scanned in the order given in ``[skills].roots``
(user root first, project root second, per config/settings.toml); when the
same skill name appears under two roots, the **earlier** root wins and the
later copy is skipped with a diagnostic.  Within a root, directories are
scanned in sorted order, so results are deterministic.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Sequence

from skills.manifest import MANIFEST_FILENAME, ManifestError, SkillManifest, validate_skill_manifest

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+")


#: P-12: small discovery cache.  Discovery runs every turn, so re-reading
#: and re-validating every manifest each time is wasted work.  The cache is
#: keyed on the roots plus a signature of their directory state: the root's
#: own mtime plus, for every candidate skill directory, the directory mtime
#: and its SKILL.toml mtime.  Any add/remove/rename or manifest edit
#: changes a signature and forces a fresh scan.  Manifests are frozen
#: dataclasses, so cached instances can be shared safely; only the returned
#: list is copied.
_CACHE_MAX_ENTRIES = 32
_DISCOVERY_CACHE: dict[tuple, list[SkillManifest]] = {}


def _root_signature(root_path: Path) -> tuple | None:
    """Mtime signature of one skill root (P-12), or ``None`` when the root
    cannot be scanned (missing/unreadable — discovery logs and skips it)."""
    try:
        root_mtime = root_path.stat().st_mtime_ns
    except OSError:
        return None
    parts: list[tuple] = [(root_path, root_mtime)]
    try:
        children = sorted(root_path.iterdir())
    except OSError:
        return None
    for child in children:
        try:
            if not child.is_dir():
                continue
            manifest_path = child / MANIFEST_FILENAME
            if not manifest_path.is_file():
                continue
            child_mtime = child.stat().st_mtime_ns
            manifest_mtime = manifest_path.stat().st_mtime_ns
        except OSError:
            continue
        parts.append((child, child_mtime, manifest_mtime))
    return tuple(parts)


def clear_discovery_cache() -> None:
    """Drop the P-12 discovery cache (used by tests and tooling)."""
    _DISCOVERY_CACHE.clear()


def discover_skills(roots: Sequence[Path]) -> list[SkillManifest]:
    """Discover valid skill manifests under ``roots`` (spec §6.11).

    Returns one :class:`SkillManifest` per valid skill, ordered by root
    precedence then directory name.  Missing roots, unreadable manifests,
    and schema violations are logged and skipped — discovery never raises
    for a single bad skill.

    P-12: results are cached on the roots' mtime signatures; an unchanged
    directory tree is served from the cache without re-reading manifests.
    """
    root_list = tuple(Path(root) for root in roots)
    cache_key = (root_list, tuple(_root_signature(r) for r in root_list))
    cached = _DISCOVERY_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)
    manifests = _discover_uncached(root_list)
    if len(_DISCOVERY_CACHE) >= _CACHE_MAX_ENTRIES:
        # Simple bound: the cache is a performance hint, never correctness.
        _DISCOVERY_CACHE.clear()
    _DISCOVERY_CACHE[cache_key] = manifests
    return list(manifests)


def _discover_uncached(root_list: tuple[Path, ...]) -> list[SkillManifest]:
    manifests: list[SkillManifest] = []
    seen: dict[str, Path] = {}
    for root_path in root_list:
        if not root_path.is_dir():
            logger.warning("skill root not found or not a directory: %s", root_path)
            continue
        try:
            children = sorted(root_path.iterdir())
        except OSError as exc:
            logger.warning("cannot scan skill root %s: %s", root_path, exc)
            continue
        for child in children:
            if not child.is_dir():
                continue
            manifest_path = child / MANIFEST_FILENAME
            if not manifest_path.is_file():
                continue
            try:
                manifest = validate_skill_manifest(manifest_path)
            except ManifestError as exc:
                logger.warning("skipping skill %s: %s", child, exc)
                continue
            previous = seen.get(manifest.name)
            if previous is not None:
                logger.warning(
                    "skill %r in %s is shadowed by an earlier root (%s); ignoring",
                    manifest.name,
                    child,
                    previous,
                )
                continue
            seen[manifest.name] = root_path
            manifests.append(manifest)
    return manifests


def rank_skills(
    query: str, skills: Sequence[SkillManifest], limit: int = 5
) -> list[SkillManifest]:
    """Rank skills for ``query`` with lightweight lexical matching
    (spec §6.11).

    Scores each skill against the query tokens over name, tags, and
    description (name matches weigh most).  No embeddings or vector
    database.  Skills with no signal score zero and are dropped; ties
    break on name so ranking is stable.  ``limit <= 0`` or an empty query
    returns no skills.
    """
    if limit <= 0:
        return []
    tokens = [t for t in _WORD_RE.findall(query.lower()) if len(t) >= 2]
    if not tokens:
        return []

    scored: list[tuple[float, str, SkillManifest]] = []
    for manifest in skills:
        name = manifest.name.lower()
        name_words = set(_WORD_RE.findall(name))
        tags = [t.lower() for t in manifest.tags]
        desc_words = [w for w in _WORD_RE.findall(manifest.description.lower())]
        score = 0.0
        for token in tokens:
            if token == name or token in name_words:
                score += 6.0
            elif token in name:
                score += 3.0
            if token in tags:
                score += 3.0
            elif any(token in tag for tag in tags):
                score += 1.5
            if token in desc_words:
                score += 1.0
            elif any(token in word for word in desc_words):
                score += 0.5
        if score > 0:
            scored.append((-score, manifest.name, manifest))

    scored.sort(key=lambda item: (item[0], item[1]))
    return [manifest for _, _, manifest in scored[:limit]]