"""Tool registry and strict argument validation (spec §6.5).

Validation is a small, closed JSON-schema subset checker: required
fields, types, enumerations, string lengths, numeric bounds, and array
sizes.  Unknown fields are rejected by default.  No ``eval`` and no
dynamic imports are ever used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from errors import HarnessError
from tools.protocol import Tool, ToolSpec

_MAX_ARGUMENTS = 64  # reject oversized argument objects


class ToolRegistryError(HarnessError):
    """Registry misuse (duplicate name, invalid spec).

    Review #42: the unused ``error_code`` class attribute was removed — no
    caller reads it (tool results carry their own ``error_code``).
    """


@dataclass(slots=True)
class ValidatedArguments:
    """Outcome of validating model-provided arguments."""

    ok: bool
    arguments: dict[str, object] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


class ToolRegistry:
    """Name-keyed collection of registered tools."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def add(self, tool: Tool) -> None:
        register_tool(self, tool)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def has(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return sorted(self._tools)

    def all(self) -> list[Tool]:
        return [self._tools[name] for name in self.names()]

    def spec(self, name: str) -> ToolSpec | None:
        tool = self._tools.get(name)
        return tool.spec() if tool is not None else None


def register_tool(registry: ToolRegistry, tool: Tool) -> None:
    """Register a tool after validating its unique name and specification.

    Rejects duplicate names, invalid schemas, and tools without a
    permission classification (``ToolSpec.__post_init__`` enforces the
    latter).
    """
    spec = tool.spec()  # raises ValueError for invalid specs
    if spec.name in registry._tools:
        raise ToolRegistryError(f"tool already registered: {spec.name}")
    _validate_schema(spec)
    registry._tools[spec.name] = tool


def _validate_schema(spec: ToolSpec) -> None:
    """Reject structurally invalid parameter schemas early."""
    params = spec.parameters
    if params.get("type", "object") != "object":
        raise ToolRegistryError(f"tool {spec.name}: root schema must be type=object")
    properties = params.get("properties")
    if properties is not None and not isinstance(properties, dict):
        raise ToolRegistryError(f"tool {spec.name}: properties must be an object")
    required = params.get("required")
    if required is not None:
        if not isinstance(required, list) or not all(isinstance(r, str) for r in required):
            raise ToolRegistryError(f"tool {spec.name}: required must be a list of strings")
        if isinstance(properties, dict):
            missing = [r for r in required if r not in properties]
            if missing:
                raise ToolRegistryError(
                    f"tool {spec.name}: required fields not in properties: {missing}"
                )


def get_model_tool_specs(registry: ToolRegistry, enabled_names: set[str]) -> list:
    """Return only enabled tool specifications in the model provider's
    required format.  Disabled tools are never exposed.
    """
    from model.schemas import ModelTool

    out = []
    for name in sorted(enabled_names):
        spec = registry.spec(name)
        if spec is None:
            continue  # silently skip names that are not registered
        out.append(ModelTool(name=spec.name, description=spec.description, parameters=spec.parameters))
    return out


# --------------------------------------------------------------------------
# Strict argument validation (closed JSON-schema subset)
# --------------------------------------------------------------------------

_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}


def validate_tool_arguments(spec: ToolSpec, arguments: Mapping[str, object]) -> ValidatedArguments:
    """Validate model-provided arguments against the registered schema.

    Rejects unknown fields by default, enforces required fields, types,
    enumerations, string lengths, path-like restrictions (no traversal in
    ``path``-typed properties), and numeric bounds.  Never uses eval or
    dynamic imports.
    """
    errors: list[str] = []
    if not isinstance(arguments, Mapping):
        return ValidatedArguments(ok=False, errors=["arguments must be an object"])
    if len(arguments) > _MAX_ARGUMENTS:
        return ValidatedArguments(ok=False, errors=[f"too many argument fields (max {_MAX_ARGUMENTS})"])

    schema = spec.parameters
    properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
    required = schema.get("required", []) if isinstance(schema, dict) else []

    # Unknown fields: rejected by default.
    for key in arguments:
        if key not in properties:
            errors.append(f"unknown field: {key}")

    # Required fields.
    for key in required:
        if key not in arguments:
            errors.append(f"missing required field: {key}")

    # Per-field checks.
    for key, value in arguments.items():
        prop = properties.get(key)
        if not isinstance(prop, dict):
            continue
        _validate_value(key, value, prop, errors, depth=0)

    if errors:
        return ValidatedArguments(ok=False, errors=errors)
    return ValidatedArguments(ok=True, arguments=dict(arguments))


def _validate_value(key: str, value: object, prop: Mapping[str, object], errors: list[str], depth: int) -> None:
    if depth > 4:
        errors.append(f"{key}: nested too deeply")
        return

    expected = prop.get("type")
    if isinstance(expected, str):
        checker = _TYPE_CHECKS.get(expected)
        if checker is not None and not checker(value):
            errors.append(f"{key}: expected type {expected}")
            return

    if "enum" in prop and value not in prop["enum"]:
        errors.append(f"{key}: must be one of {list(prop['enum'])}")

    if isinstance(value, str):
        if "minLength" in prop and len(value) < prop["minLength"]:
            errors.append(f"{key}: shorter than minLength {prop['minLength']}")
        if "maxLength" in prop and len(value) > prop["maxLength"]:
            errors.append(f"{key}: longer than maxLength {prop['maxLength']}")
        if prop.get("format") == "path" and _path_unsafe(value):
            errors.append(f"{key}: unsafe path (traversal or drive/UNC forms are not allowed)")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in prop and value < prop["minimum"]:
            errors.append(f"{key}: below minimum {prop['minimum']}")
        if "maximum" in prop and value > prop["maximum"]:
            errors.append(f"{key}: above maximum {prop['maximum']}")

    if isinstance(value, list):
        if "minItems" in prop and len(value) < prop["minItems"]:
            errors.append(f"{key}: fewer than minItems {prop['minItems']}")
        if "maxItems" in prop and len(value) > prop["maxItems"]:
            errors.append(f"{key}: more than maxItems {prop['maxItems']}")
        items_schema = prop.get("items")
        if isinstance(items_schema, dict):
            for i, item in enumerate(value):
                _validate_value(f"{key}[{i}]", item, items_schema, errors, depth + 1)

    if isinstance(value, dict):
        sub_props = prop.get("properties", {})
        sub_required = prop.get("required", [])
        for sub_key in value:
            if sub_key not in sub_props:
                errors.append(f"{key}.{sub_key}: unknown field")
        for sub_key in sub_required:
            if sub_key not in value:
                errors.append(f"{key}.{sub_key}: missing required field")
        for sub_key, sub_value in value.items():
            sub_prop = sub_props.get(sub_key)
            if isinstance(sub_prop, dict):
                _validate_value(f"{key}.{sub_key}", sub_value, sub_prop, errors, depth + 1)


def _path_unsafe(value: str) -> bool:
    """True for traversal segments or drive/UNC forms.

    §6.3 step 8: a leading slash is no longer rejected — absolute paths are
    legitimate for extra roots, and the resolver (:func:
    ``tools.filesystem.resolve_authorized_roots``) is the containment guard.
    Traversal and drive/UNC forms stay rejected here.
    """
    if not value:
        return False
    from pathlib import PurePosixPath, PureWindowsPath

    for part in PurePosixPath(value).parts:
        if part == "..":
            return True
    if PureWindowsPath(value).drive != "":
        return True
    # UNC form: \\server\share (two leading backslashes).
    if value.startswith("\\\\"):
        return True
    # A colon in the first segment is a drive-like marker (C:...).  Split on
    # both separators so \\?\C:\... style forms are caught too.
    first = value.replace("\\", "/", 1).split("/", 1)[0]
    return ":" in first