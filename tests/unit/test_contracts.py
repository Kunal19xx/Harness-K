"""Unit tests for the core data contracts (spec §5)."""
from __future__ import annotations

import pytest

from agent.state import (
    AGENT_STATUSES,
    STATUS_IDLE,
    AgentConfig,
    AgentResult,
    AgentState,
    StopDecision,
)
from errors import HarnessError
from model.schemas import ChatMessage, ModelEvent, ModelEventKind, ModelTool, ToolCallDelta
from tools.protocol import Tool, ToolCall, ToolContext, ToolResult, ToolSpec


# ---- ChatMessage ----

def test_chat_message_create():
    m = ChatMessage.create("user", "hello")
    assert m.role == "user"
    assert m.id and m.created_at > 0
    assert m.tool_call_id is None
    assert m.metadata == {}


def test_chat_message_rejects_bad_role():
    with pytest.raises(ValueError):
        ChatMessage(id="x", role="developer", content="", created_at=0.0)


# ---- ToolCall / ToolResult ----

def test_tool_call_defaults():
    c = ToolCall(id="call_1", name="read_file")
    assert c.arguments == {}
    with pytest.raises(ValueError):
        ToolCall(id="", name="read_file")
    with pytest.raises(ValueError):
        ToolCall(id="c", name="bad name!")


def test_tool_result_defaults():
    r = ToolResult(tool_call_id="c", name="read_file", content="ok", ok=True)
    assert r.error_code is None
    assert r.truncated is False
    assert r.metadata == {}


# ---- ToolSpec ----

def _spec(**kw):
    base = dict(name="read_file", description="Read a file", parameters={"type": "object"}, risk="low", group="filesystem")
    base.update(kw)
    return ToolSpec(**base)


def test_tool_spec_validates():
    assert _spec().name == "read_file"
    with pytest.raises(ValueError):
        _spec(risk="critical")
    with pytest.raises(ValueError):
        _spec(group="network")
    with pytest.raises(ValueError):
        _spec(name="")
    with pytest.raises(ValueError):
        _spec(description="  ")


def test_tool_is_abstract():
    with pytest.raises(TypeError):
        Tool()  # type: ignore[abstract]


# ---- AgentConfig / AgentState ----

def test_agent_config_defaults_match_spec():
    c = AgentConfig()
    assert (c.max_steps, c.max_tool_calls, c.max_parallel_tools) == (20, 30, 2)
    assert c.tool_timeout_seconds == 30.0
    assert c.max_tool_output_chars == 20_000
    assert c.approval_mode == "ask"
    assert c.enabled_tools == [] and c.enabled_skills == []


def test_agent_state_lifecycle():
    s = AgentState.start("sess")
    assert s.status == "thinking"
    assert s.run_id and s.session_id == "sess"
    assert s.step == 0 and not s.cancel_requested
    assert set(AGENT_STATUSES) >= {"idle", "awaiting_approval", "executing_tool", "completed", "cancelled", "failed"}
    with pytest.raises(ValueError):
        AgentState(run_id="r", session_id="s", status="napping")


def test_agent_result_status():
    AgentResult(run_id="r", session_id="s", status="completed")
    with pytest.raises(ValueError):
        AgentResult(run_id="r", session_id="s", status="thinking")


def test_stop_decision():
    d = StopDecision(action="continue")
    assert d.reason is None


# ---- Model schemas ----

def test_model_tool_openai_format():
    t = ModelTool(name="read_file", description="Read", parameters={"type": "object"})
    payload = t.to_openai()
    assert payload["type"] == "function"
    assert payload["function"]["name"] == "read_file"


def test_model_event_and_delta():
    e = ModelEvent(kind=ModelEventKind.TOOL_CALL_DELTA, delta=ToolCallDelta(index=0, call_id="c1"))
    assert e.kind == "tool_call_delta"
    assert e.delta.index == 0 and e.delta.call_id == "c1"


# ---- Errors ----

def test_all_errors_share_base():
    import errors

    names = [
        "ModelUnavailable", "ModelProtocolError", "InvalidToolCall", "ToolNotFound",
        "ToolValidationError", "PermissionDenied", "ApprovalTimeout",
        "SandboxUnavailable", "SandboxExecutionError", "ToolTimeout",
        "ToolOutputLimitExceeded", "WorkspaceViolation", "SkillLoadError",
        "StorageError", "AgentStepLimitExceeded", "AgentCancelled", "ConfigError",
    ]
    for name in names:
        exc_cls = getattr(errors, name)
        assert issubclass(exc_cls, HarnessError)
        assert exc_cls().user_message  # every error has a safe user message


def test_every_package_imports():
    import app, config_loader, memory, model, permissions, sandbox, skills, storage, tools, ui  # noqa: F401