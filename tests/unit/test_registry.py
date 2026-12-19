"""Step 2 unit tests: tool registry and strict argument validation."""
from __future__ import annotations

import pytest

from tools.protocol import Tool, ToolContext, ToolResult, ToolSpec
from tools.registry import (
    ToolRegistry,
    ToolRegistryError,
    get_model_tool_specs,
    register_tool,
    validate_tool_arguments,
)


class EchoTool(Tool):
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="echo",
            description="Echo the message back.",
            parameters={
                "type": "object",
                "properties": {
                    "message": {"type": "string", "minLength": 1, "maxLength": 100},
                    "times": {"type": "integer", "minimum": 1, "maximum": 5, "default": 1},
                    "mode": {"type": "string", "enum": ["plain", "loud"], "default": "plain"},
                    "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
                },
                "required": ["message"],
            },
            risk="low",
            group="filesystem",
            parallel_safe=True,
        )

    async def execute(self, arguments, context):
        return ToolResult(tool_call_id="", name="echo", content="ok", ok=True)


@pytest.fixture()
def registry() -> ToolRegistry:
    reg = ToolRegistry()
    register_tool(reg, EchoTool())
    return reg


class TestRegistry:
    def test_add_and_lookup(self, registry):
        assert registry.has("echo")
        assert registry.names() == ["echo"]
        assert registry.get("echo") is not None
        assert registry.get("nope") is None

    def test_duplicate_name_rejected(self, registry):
        with pytest.raises(ToolRegistryError):
            register_tool(registry, EchoTool())

    def test_invalid_spec_rejected(self):
        class Bad(Tool):
            def spec(self):
                return ToolSpec(
                    name="bad tool!",  # invalid characters
                    description="x",
                    parameters={},
                    risk="low",
                    group="filesystem",
                )

            async def execute(self, arguments, context):
                raise AssertionError

        reg = ToolRegistry()
        with pytest.raises(ValueError):
            register_tool(reg, Bad())

    def test_required_field_must_exist_in_properties(self):
        class Bad(Tool):
            def spec(self):
                return ToolSpec(
                    name="badreq",
                    description="x",
                    parameters={
                        "type": "object",
                        "properties": {"a": {"type": "string"}},
                        "required": ["b"],
                    },
                    risk="low",
                    group="filesystem",
                )

            async def execute(self, arguments, context):
                raise AssertionError

        with pytest.raises(ToolRegistryError):
            register_tool(ToolRegistry(), Bad())

    def test_model_specs_only_enabled(self, registry):
        register_tool(registry, _SecondTool())
        specs = get_model_tool_specs(registry, {"echo"})
        assert [s.name for s in specs] == ["echo"]
        specs = get_model_tool_specs(registry, {"echo", "second", "ghost"})
        assert [s.name for s in specs] == ["echo", "second"]


class _SecondTool(Tool):
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="second",
            description="Second tool.",
            parameters={"type": "object", "properties": {}},
            risk="low",
            group="filesystem",
        )

    async def execute(self, arguments, context):
        return ToolResult(tool_call_id="", name="second", content="ok", ok=True)


class TestValidateArguments:
    def _spec(self, registry: ToolRegistry) -> ToolSpec:
        return registry.get("echo").spec()

    def test_valid(self, registry):
        result = validate_tool_arguments(self._spec(registry), {"message": "hi", "times": 2})
        assert result.ok
        assert result.arguments == {"message": "hi", "times": 2}

    def test_missing_required(self, registry):
        result = validate_tool_arguments(self._spec(registry), {})
        assert not result.ok
        assert any("missing required" in e for e in result.errors)

    def test_unknown_field_rejected(self, registry):
        result = validate_tool_arguments(self._spec(registry), {"message": "hi", "evil": 1})
        assert not result.ok
        assert any("unknown field" in e for e in result.errors)

    def test_type_mismatch(self, registry):
        result = validate_tool_arguments(self._spec(registry), {"message": 5})
        assert not result.ok
        assert any("expected type string" in e for e in result.errors)

    def test_bool_is_not_integer(self, registry):
        result = validate_tool_arguments(self._spec(registry), {"message": "x", "times": True})
        assert not result.ok

    def test_enum(self, registry):
        assert validate_tool_arguments(self._spec(registry), {"message": "x", "mode": "loud"}).ok
        result = validate_tool_arguments(self._spec(registry), {"message": "x", "mode": "quiet"})
        assert not result.ok
        assert any("must be one of" in e for e in result.errors)

    def test_numeric_bounds(self, registry):
        assert not validate_tool_arguments(self._spec(registry), {"message": "x", "times": 0}).ok
        assert not validate_tool_arguments(self._spec(registry), {"message": "x", "times": 6}).ok

    def test_string_length(self, registry):
        assert not validate_tool_arguments(self._spec(registry), {"message": ""}).ok
        assert not validate_tool_arguments(
            self._spec(registry), {"message": "x" * 101}
        ).ok

    def test_array_items_and_max(self, registry):
        assert validate_tool_arguments(self._spec(registry), {"message": "x", "tags": ["a"]}).ok
        result = validate_tool_arguments(
            self._spec(registry), {"message": "x", "tags": ["a", 1]}
        )
        assert not result.ok
        result = validate_tool_arguments(
            self._spec(registry), {"message": "x", "tags": ["a", "b", "c", "d"]}
        )
        assert not result.ok

    def test_path_traversal_rejected(self, registry):
        spec = ToolSpec(
            name="paths",
            description="x",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string", "format": "path"}},
                "required": ["path"],
            },
            risk="low",
            group="filesystem",
        )
        assert validate_tool_arguments(spec, {"path": "src/main.py"}).ok
        assert not validate_tool_arguments(spec, {"path": "../etc/passwd"}).ok
        assert not validate_tool_arguments(spec, {"path": "a/../../b"}).ok
        # §6.3 step 8: absolute paths pass validation now — the resolver is
        # the containment guard — but traversal stays rejected, including
        # inside absolute paths, and drive/UNC forms stay rejected.
        assert validate_tool_arguments(spec, {"path": "/etc/passwd"}).ok
        assert not validate_tool_arguments(spec, {"path": "/a/../b"}).ok
        assert not validate_tool_arguments(spec, {"path": "C:\\Windows\\x"}).ok
        assert not validate_tool_arguments(spec, {"path": "\\\\server\\share"}).ok

    def test_non_object_arguments(self, registry):
        result = validate_tool_arguments(self._spec(registry), "nope")  # type: ignore[arg-type]
        assert not result.ok

def test_tool_registry_error_has_no_error_code():
    # Review #42: the unused error_code class attribute was removed (nothing
    # read it; tool results carry their own error_code); registry misuse
    # still raises with a useful message.
    assert not hasattr(ToolRegistryError, "error_code")
    assert "duplicate" in str(ToolRegistryError("duplicate"))
