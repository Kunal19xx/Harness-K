"""Step 5 unit tests: skill manifests, discovery, ranking, loading
(spec §6.11, §16 Phase 5).

Skills are instruction bundles: discovery reads metadata only, loading is
bounded and root-contained, and nothing is ever executed.
"""
from __future__ import annotations

import logging

import pytest

from agent.prompts import SkillContext
from skills.discovery import discover_skills, rank_skills
from skills.loader import SkillLoadError, load_selected_skills, load_skill
from skills.manifest import (
    DEFAULT_MAX_INSTRUCTION_CHARS,
    ManifestError,
    validate_skill_manifest,
)

MINIMAL_TOML = """\
name = "demo"
version = "1.0.0"
description = "demo skill"
entry_instruction = "instructions.md"
"""


def make_skill(root, name="demo", toml=None, instructions="# body\ninstructions here\n"):
    d = root / name
    d.mkdir(parents=True)
    if toml is None:
        toml = (
            f'name = "{name}"\n'
            'version = "1.0.0"\n'
            'description = "demo skill"\n'
            'entry_instruction = "instructions.md"\n'
        )
    (d / "SKILL.toml").write_text(toml)
    if instructions is not None:
        (d / "instructions.md").write_text(instructions)
    return d


# ---------------------------------------------------------------- manifest


class TestValidateManifest:
    def test_minimal_valid(self, tmp_path):
        d = make_skill(tmp_path)
        m = validate_skill_manifest(d / "SKILL.toml")
        assert m.name == "demo"
        assert m.version == "1.0.0"
        assert m.description == "demo skill"
        assert m.entry_instruction == "instructions.md"
        assert m.tools == ()
        assert m.tags == ()
        assert m.enabled is True
        assert m.max_instruction_chars == DEFAULT_MAX_INSTRUCTION_CHARS
        assert m.path == d
        assert m.instruction_path == d / "instructions.md"

    def test_full_manifest(self, tmp_path):
        toml = (
            'name = "full"\n'
            'version = "2.1.0"\n'
            'description = "everything"\n'
            'entry_instruction = "refs/guide.md"\n'
            'tools = ["read_file", "search_files"]\n'
            'tags = ["code", "docs"]\n'
            'enabled = false\n'
            "max_instruction_chars = 4096\n"
        )
        d = make_skill(tmp_path, name="full", toml=toml)
        (d / "refs").mkdir()
        (d / "refs" / "guide.md").write_text("x")
        m = validate_skill_manifest(d / "SKILL.toml")
        assert m.tools == ("read_file", "search_files")
        assert m.tags == ("code", "docs")
        assert m.enabled is False
        assert m.max_instruction_chars == 4096

    def test_unknown_field_rejected(self, tmp_path):
        d = make_skill(tmp_path, toml=MINIMAL_TOML + 'author = "someone"\n')
        with pytest.raises(ManifestError, match="unknown field"):
            validate_skill_manifest(d / "SKILL.toml")

    @pytest.mark.parametrize("missing", ["name", "version", "description", "entry_instruction"])
    def test_required_fields(self, tmp_path, missing):
        lines = [ln for ln in MINIMAL_TOML.splitlines() if not ln.startswith(missing)]
        d = make_skill(tmp_path, toml="\n".join(lines) + "\n")
        with pytest.raises(ManifestError, match=missing):
            validate_skill_manifest(d / "SKILL.toml")

    @pytest.mark.parametrize("bad_name", ["Demo", "has space", "-lead", "", "sla/sh"])
    def test_invalid_name(self, tmp_path, bad_name):
        toml = MINIMAL_TOML.replace('name = "demo"', f'name = "{bad_name}"')
        d = make_skill(tmp_path, toml=toml)
        with pytest.raises(ManifestError, match="name"):
            validate_skill_manifest(d / "SKILL.toml")

    @pytest.mark.parametrize(
        "bad_entry",
        [
            "/etc/passwd",
            "../outside.md",
            "refs/../../outside.md",
            "missing.md",
        ],
    )
    def test_invalid_entry_instruction(self, tmp_path, bad_entry):
        toml = MINIMAL_TOML.replace(
            'entry_instruction = "instructions.md"', f'entry_instruction = "{bad_entry}"'
        )
        d = make_skill(tmp_path, toml=toml)
        with pytest.raises(ManifestError, match="entry_instruction"):
            validate_skill_manifest(d / "SKILL.toml")

    @pytest.mark.parametrize("bad_tool", ["BadTool", "has space", "../x", "_lead"])
    def test_invalid_tool_reference(self, tmp_path, bad_tool):
        toml = MINIMAL_TOML + f'tools = ["{bad_tool}"]\n'
        d = make_skill(tmp_path, toml=toml)
        with pytest.raises(ManifestError, match="tools"):
            validate_skill_manifest(d / "SKILL.toml")

    def test_duplicate_tools_rejected(self, tmp_path):
        d = make_skill(tmp_path, toml=MINIMAL_TOML + 'tools = ["read_file", "read_file"]\n')
        with pytest.raises(ManifestError, match="duplicate"):
            validate_skill_manifest(d / "SKILL.toml")

    @pytest.mark.parametrize("field", ["tools", "tags"])
    def test_string_list_type(self, tmp_path, field):
        d = make_skill(tmp_path, toml=MINIMAL_TOML + f'{field} = "not a list"\n')
        with pytest.raises(ManifestError, match=field):
            validate_skill_manifest(d / "SKILL.toml")

    def test_enabled_must_be_bool(self, tmp_path):
        d = make_skill(tmp_path, toml=MINIMAL_TOML + 'enabled = "yes"\n')
        with pytest.raises(ManifestError, match="enabled"):
            validate_skill_manifest(d / "SKILL.toml")

    @pytest.mark.parametrize("value", ["0", "-5", "200001", '"big"'])
    def test_max_instruction_chars_bounds(self, tmp_path, value):
        d = make_skill(tmp_path, toml=MINIMAL_TOML + f"max_instruction_chars = {value}\n")
        with pytest.raises(ManifestError, match="max_instruction_chars"):
            validate_skill_manifest(d / "SKILL.toml")

    def test_bad_toml(self, tmp_path):
        d = make_skill(tmp_path, toml="name = [unclosed\n")
        with pytest.raises(ManifestError, match="TOML"):
            validate_skill_manifest(d / "SKILL.toml")

    def test_missing_manifest_file(self, tmp_path):
        with pytest.raises(ManifestError, match="cannot read"):
            validate_skill_manifest(tmp_path / "nope" / "SKILL.toml")


# ---------------------------------------------------------------- discovery


class TestDiscover:
    def test_finds_valid_skills(self, tmp_path):
        make_skill(tmp_path, "alpha")
        make_skill(tmp_path, "beta")
        found = discover_skills([tmp_path])
        assert [m.name for m in found] == ["alpha", "beta"]  # sorted, deterministic

    def test_invalid_skills_skipped_with_diagnostic(self, tmp_path, caplog):
        make_skill(tmp_path, "good")
        make_skill(tmp_path, "bad", toml='name = "bad"\n')  # missing fields
        with caplog.at_level(logging.WARNING):
            found = discover_skills([tmp_path])
        assert [m.name for m in found] == ["good"]
        assert "bad" in caplog.text

    def test_missing_root_ignored(self, tmp_path, caplog):
        with caplog.at_level(logging.WARNING):
            assert discover_skills([tmp_path / "nonexistent"]) == []
        assert "not found" in caplog.text

    def test_files_in_root_ignored(self, tmp_path):
        (tmp_path / "stray.txt").write_text("x")
        make_skill(tmp_path)
        assert [m.name for m in discover_skills([tmp_path])] == ["demo"]

    def test_earlier_root_wins(self, tmp_path, caplog):
        root_a, root_b = tmp_path / "a", tmp_path / "b"
        make_skill(root_a, "demo", instructions="from A\n")
        make_skill(root_b, "demo", instructions="from B\n")
        with caplog.at_level(logging.WARNING):
            found = discover_skills([root_a, root_b])
        assert [m.name for m in found] == ["demo"]
        assert found[0].root == root_a
        assert "shadowed" in caplog.text

    def test_metadata_only_no_instruction_read(self, tmp_path):
        # Binary garbage in the instruction body must not matter: discovery
        # reads manifests only and never loads instruction documents.
        make_skill(tmp_path, instructions="\x00\x01 not utf-8 at all \xff")
        assert [m.name for m in discover_skills([tmp_path])] == ["demo"]


# ------------------------------------------------------------------ ranking


class TestRank:
    def _skills(self, tmp_path):
        make_skill(
            tmp_path,
            "code-review",
            toml=(
                'name = "code-review"\nversion = "1.0.0"\n'
                'description = "Review code changes"\n'
                'entry_instruction = "instructions.md"\ntags = ["code", "review"]\n'
            ),
        )
        make_skill(
            tmp_path,
            "changelog",
            toml=(
                'name = "changelog"\nversion = "1.0.0"\n'
                'description = "Summarize commits into release notes"\n'
                'entry_instruction = "instructions.md"\ntags = ["docs"]\n'
            ),
        )
        return discover_skills([tmp_path])

    def test_name_match_beats_description(self, tmp_path):
        skills = self._skills(tmp_path)
        ranked = rank_skills("review the code", skills)
        assert ranked[0].name == "code-review"

    def test_no_match_returns_empty(self, tmp_path):
        skills = self._skills(tmp_path)
        assert rank_skills("quantum physics", skills) == []

    def test_limit(self, tmp_path):
        skills = self._skills(tmp_path)
        assert len(rank_skills("code", skills, limit=1)) == 1

    def test_stable_tie_break(self, tmp_path):
        make_skill(
            tmp_path,
            "zeta",
            toml=(
                'name = "zeta"\nversion = "1.0.0"\ndescription = "alpha topic"\n'
                'entry_instruction = "instructions.md"\n'
            ),
        )
        make_skill(
            tmp_path,
            "alpha",
            toml=(
                'name = "alpha"\nversion = "1.0.0"\ndescription = "alpha topic"\n'
                'entry_instruction = "instructions.md"\n'
            ),
        )
        skills = discover_skills([tmp_path])
        assert [m.name for m in rank_skills("topic", skills)] == ["alpha", "zeta"]

    @pytest.mark.parametrize("query", ["", "a", "   ", "!!"])
    def test_degenerate_queries(self, tmp_path, query):
        assert rank_skills(query, self._skills(tmp_path)) == []

    def test_limit_zero(self, tmp_path):
        assert rank_skills("code", self._skills(tmp_path), limit=0) == []


# ------------------------------------------------------------------- loader


class TestLoader:
    def test_loads_instructions_and_metadata(self, tmp_path):
        make_skill(
            tmp_path,
            toml=(
                'name = "demo"\nversion = "0.2"\ndescription = "d"\n'
                'entry_instruction = "instructions.md"\ntools = ["read_file"]\n'
                'tags = ["t"]\n'
            ),
            instructions="SKILL BODY\n",
        )
        ctx = load_skill("demo", [tmp_path])
        assert isinstance(ctx, SkillContext)
        assert ctx.name == "demo"
        assert ctx.instructions == "SKILL BODY\n"
        assert ctx.version == "0.2"
        assert ctx.suggested_tools == ("read_file",)
        assert ctx.path == tmp_path / "demo"

    def test_truncation_at_caller_limit(self, tmp_path):
        make_skill(tmp_path, instructions="x" * 500)
        ctx = load_skill("demo", [tmp_path], max_chars=100)
        assert len(ctx.instructions) < 500
        assert ctx.instructions.endswith("[instructions truncated]")

    def test_manifest_limit_is_a_cap(self, tmp_path):
        make_skill(
            tmp_path,
            toml=MINIMAL_TOML + "max_instruction_chars = 50\n",
            instructions="y" * 200,
        )
        ctx = load_skill("demo", [tmp_path], max_chars=10_000)
        assert len(ctx.instructions) < 200
        assert "[instructions truncated]" in ctx.instructions

    def test_unknown_skill_raises(self, tmp_path):
        with pytest.raises(SkillLoadError, match="not found"):
            load_skill("ghost", [tmp_path])

    def test_disabled_skill_refused(self, tmp_path):
        make_skill(tmp_path, toml=MINIMAL_TOML + "enabled = false\n")
        with pytest.raises(SkillLoadError, match="disabled"):
            load_skill("demo", [tmp_path])

    def test_symlink_escape_rejected_at_discovery(self, tmp_path):
        import os

        d = make_skill(tmp_path)
        outside = tmp_path / "outside.md"
        outside.write_text("secret host file\n")
        (d / "instructions.md").unlink()
        os.symlink(outside, d / "instructions.md")
        # Discovery validates containment: the skill is skipped, not loaded.
        assert discover_skills([tmp_path]) == []
        with pytest.raises(SkillLoadError, match="not found"):
            load_skill("demo", [tmp_path])

    def test_load_selected_mixes_success_and_diagnostics(self, tmp_path):
        make_skill(tmp_path)
        make_skill(tmp_path, "other")
        contexts, diagnostics = load_selected_skills(["demo", "ghost", "other"], [tmp_path])
        assert [c.name for c in contexts] == ["demo", "other"]
        assert len(diagnostics) == 1
        assert "ghost" in diagnostics[0]

    def test_selected_skills_never_grant_tools(self, tmp_path):
        make_skill(
            tmp_path,
            toml=MINIMAL_TOML + 'tools = ["run_command", "browse_web"]\n',
        )
        ctx = load_skill("demo", [tmp_path])
        # Advisory metadata only — the loop/UI must not treat these as
        # enabled tools.
        assert ctx.suggested_tools == ("run_command", "browse_web")
        assert not hasattr(ctx, "enabled_tools")

class TestDiscoveryOncePerTurn:
    def test_load_selected_discovers_once(self, tmp_path, monkeypatch):
        # L-04: one discovery pass per load_selected_skills call, not one
        # per skill.
        import skills.loader as loader_mod

        make_skill(tmp_path, "demo-a")
        make_skill(tmp_path, "demo-b")
        calls = {"n": 0}
        real = loader_mod.discover_skills

        def counting(roots):
            calls["n"] += 1
            return real(roots)

        monkeypatch.setattr(loader_mod, "discover_skills", counting)
        contexts, diagnostics = loader_mod.load_selected_skills(
            ["demo-a", "demo-b"], [tmp_path]
        )
        assert [c.name for c in contexts] == ["demo-a", "demo-b"]
        assert diagnostics == []
        assert calls["n"] == 1

    def test_explicit_manifests_skip_discovery(self, tmp_path):
        # The loop hands over its already-discovered manifests (auto-select
        # ranking) so the turn discovers exactly once.
        import skills.loader as loader_mod

        make_skill(tmp_path, "demo-a")
        discovered = discover_skills([tmp_path])
        contexts, diagnostics = loader_mod.load_selected_skills(
            ["demo-a"], [tmp_path], manifests=discovered
        )
        assert [c.name for c in contexts] == ["demo-a"]
        assert diagnostics == []


class TestDiscoveryCache:
    def test_cache_avoids_rereading_manifests(self, tmp_path, monkeypatch):
        # P-12: an unchanged root tree is served from the cache without
        # re-reading manifests; any edit invalidates the entry.
        import skills.discovery as disc

        make_skill(tmp_path)
        calls = {"n": 0}
        real_validate = disc.validate_skill_manifest

        def counting_validate(path):
            calls["n"] += 1
            return real_validate(path)

        monkeypatch.setattr(disc, "validate_skill_manifest", counting_validate)
        disc.clear_discovery_cache()
        first = disc.discover_skills([tmp_path])
        assert calls["n"] == 1
        second = disc.discover_skills([tmp_path])
        assert calls["n"] == 1  # cache hit — no revalidation
        assert [m.name for m in second] == [m.name for m in first]

        # Editing the manifest changes its mtime -> fresh scan.
        (tmp_path / "demo" / "SKILL.toml").write_text(
            MINIMAL_TOML.replace(
                'description = "demo skill"', 'description = "edited"'
            )
        )
        third = disc.discover_skills([tmp_path])
        assert calls["n"] == 2
        assert third[0].description == "edited"

        # Adding a skill changes the root mtime -> fresh scan.
        make_skill(tmp_path, "second-skill")
        fourth = disc.discover_skills([tmp_path])
        assert {m.name for m in fourth} == {"demo", "second-skill"}

    def test_cache_bounded(self, tmp_path):
        # The cache is a performance hint and never grows without bound.
        import skills.discovery as disc

        disc.clear_discovery_cache()
        for i in range(disc._CACHE_MAX_ENTRIES + 5):
            disc.discover_skills([tmp_path / f"missing-{i}"])
        assert len(disc._DISCOVERY_CACHE) <= disc._CACHE_MAX_ENTRIES
