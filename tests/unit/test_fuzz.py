"""Seeded randomized fuzz tests (review test gap: fuzz/property tests for
``_parse_patch`` and ``validate_tool_arguments``).

hypothesis is not installable offline, so these use stdlib ``random`` with
fixed seeds.  The contracts checked are the ones that matter for robustness:

* ``_parse_patch`` either raises :class:`PatchError` or returns a list of
  parsed files — it never crashes with an unexpected exception and never
  loops forever.
* ``validate_tool_arguments`` always returns ``ValidatedArguments`` — when
  ``ok`` is true the arguments satisfy the registered schema subset; it
  never raises and never loops forever (nested structures are depth-capped).

Inputs are kept small so even pathological cases terminate quickly.
"""
from __future__ import annotations

import random
import string

import pytest

from tools.editing import PatchError, _parse_patch
from tools.protocol import ToolSpec
from tools.registry import validate_tool_arguments

_SEEDS = list(range(25))

_VALID_PATCH = """\
diff --git a/a.txt b/a.txt
--- a/a.txt
+++ b/a.txt
@@ -1,2 +1,3 @@
 line one
-line two
+line two (edited)
+line three
"""

_PATCH_LINES = [
    "--- a/x.txt",
    "+++ b/x.txt",
    "--- /dev/null",
    "+++ b/new.txt",
    "@@ -1,2 +1,3 @@",
    "@@ -0,0 +1,1 @@",
    "@@ -1 +1 @@",
    "+added",
    "-removed",
    " context",
    "diff --git a/x b/x",
    "index 1234567..89abcde 100644",
    "old mode 100644",
    "new mode 100755",
    "",
    "---",
    "+++",
    "@@",
    "\t",
]


def _random_text(rng: random.Random, max_len: int = 120) -> str:
    alphabet = string.printable.replace("\x0b", "").replace("\x0c", "")
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, max_len)))


def _random_patch(rng: random.Random) -> str:
    n_lines = rng.randint(0, 20)
    return "\n".join(rng.choice(_PATCH_LINES) for _ in range(n_lines))


def _mutated_patch(rng: random.Random) -> str:
    """Valid patch, then random mutations: line drops, swaps, char flips."""
    lines = _VALID_PATCH.splitlines()
    for _ in range(rng.randint(1, 5)):
        op = rng.random()
        if op < 0.3 and lines:
            del lines[rng.randrange(len(lines))]
        elif op < 0.5 and lines:
            i, j = rng.randrange(len(lines)), rng.randrange(len(lines))
            lines[i], lines[j] = lines[j], lines[i]
        elif op < 0.7 and lines:
            i = rng.randrange(len(lines))
            lines[i] = _random_text(rng, 40)
        else:
            lines.insert(rng.randrange(len(lines) + 1), rng.choice(_PATCH_LINES))
    return "\n".join(lines)


@pytest.mark.parametrize("seed", _SEEDS)
def test_parse_patch_contracts(seed):
    rng = random.Random(seed)
    for _ in range(40):
        kind = rng.random()
        if kind < 0.34:
            patch = _random_text(rng)
        elif kind < 0.67:
            patch = _random_patch(rng)
        else:
            patch = _mutated_patch(rng)
        try:
            result = _parse_patch(patch)
        except PatchError:
            continue  # rejection is a valid outcome
        # A successful parse must return a list of parsed files.
        assert isinstance(result, list)
        assert len(patch) < 10_000


@pytest.mark.parametrize("seed", _SEEDS)
def test_parse_patch_valid_patch_still_parses(seed):
    # Sanity: the mutations above never affect the known-good patch itself.
    del seed
    result = _parse_patch(_VALID_PATCH)
    assert isinstance(result, list) and len(result) == 1


# ---------------------------------------------------------------------------
# validate_tool_arguments
# ---------------------------------------------------------------------------

_FUZZ_SPEC = ToolSpec(
    name="fuzz_tool",
    description="Spec for argument fuzzing.",
    parameters={
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 1, "maxLength": 10},
            "mode": {"type": "string", "enum": ["fast", "slow"]},
            "count": {"type": "integer", "minimum": 0, "maximum": 5},
            "ratio": {"type": "number"},
            "flag": {"type": "boolean"},
            "items": {"type": "array"},
            "meta": {"type": "object"},
            "path": {"type": "string", "format": "path"},
        },
        "required": ["name"],
    },
    risk="low",
    group="filesystem",
)

_VALUE_POOL = [
    "x", "", "a" * 50, None, True, False, 0, 5, -1, 3.5, "fast", "slow",
    [], ["a", 1], {}, {"k": "v"}, "../etc/passwd", "/abs/path", "a" * 5,
    2**62, float("inf"), "nested", {"deep": {"deeper": {"deepest": {"x": 1}}}},
]


def _random_arguments(rng: random.Random) -> dict:
    args: dict = {}
    for key, _prop in _FUZZ_SPEC.parameters["properties"].items():
        if rng.random() < 0.7:  # sometimes omit fields (required ones too)
            args[key] = rng.choice(_VALUE_POOL)
    if rng.random() < 0.3:
        args[rng.choice(["unknown_field", "extra", "path2"])] = rng.choice(_VALUE_POOL)
    return args


def _check_conforming(args: dict) -> bool:
    """Independent shallow check of the ok=True contract."""
    props = _FUZZ_SPEC.parameters["properties"]
    required = _FUZZ_SPEC.parameters["required"]
    if not all(k in props for k in args):
        return False
    if not all(k in args for k in required):
        return False
    checks = {
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "array": lambda v: isinstance(v, list),
        "object": lambda v: isinstance(v, dict),
    }
    for key, value in args.items():
        checker = checks.get(props[key].get("type", ""))
        if checker is not None and not checker(value):
            return False
    return True


@pytest.mark.parametrize("seed", _SEEDS)
def test_validate_tool_arguments_never_crashes(seed):
    rng = random.Random(seed)
    for _ in range(60):
        args = _random_arguments(rng)
        result = validate_tool_arguments(_FUZZ_SPEC, args)
        assert result.ok or result.errors
        if result.ok:
            assert _check_conforming(args), f"ok=True but non-conforming: {args!r}"
        else:
            assert isinstance(result.errors, list) and result.errors
            assert all(isinstance(e, str) for e in result.errors)


@pytest.mark.parametrize("seed", _SEEDS)
def test_validate_tool_arguments_non_mapping_rejected(seed):
    rng = random.Random(seed)
    for bad in [None, "string", 42, ["list"], object()]:
        result = validate_tool_arguments(_FUZZ_SPEC, bad)  # type: ignore[arg-type]
        assert not result.ok


@pytest.mark.parametrize("seed", _SEEDS)
def test_validate_tool_arguments_conforming_args_pass(seed):
    # Random conforming arguments must validate ok.
    rng = random.Random(seed)
    for _ in range(20):
        args = {
            "name": "n" + "".join(rng.choices(string.ascii_letters, k=rng.randint(0, 9))),
            "count": rng.randint(0, 5),
            "flag": rng.random() < 0.5,
            "ratio": rng.random(),
            "items": [rng.randint(0, 9) for _ in range(rng.randint(0, 3))],
            # meta has no nested schema: the strict validator rejects
            # unknown fields at every depth, so only an empty object passes.
            "meta": {},
            "path": rng.choice(["a/b.txt", "./c.txt", "d/e/f.txt"]),
        }
        if rng.random() < 0.5:
            args["mode"] = rng.choice(["fast", "slow"])
        result = validate_tool_arguments(_FUZZ_SPEC, args)
        assert result.ok, f"conforming args rejected: {result.errors}"
