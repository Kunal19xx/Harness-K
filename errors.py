"""Typed errors for the local agent harness (spec §13).

Expected operational failures map onto these types.  Stack traces stay in
local debug logs only; ``user_message`` must never contain environment
variables, credentials, full host paths, or authorization headers, because
it may be shown to the user and fed back into model context.
"""
from __future__ import annotations


class HarnessError(Exception):
    """Base class for all harness errors."""

    #: Short, safe, user-visible description.
    user_message: str = "Operation failed."

    def __init__(self, message: str = "", *, debug_detail: str = "") -> None:
        super().__init__(message or self.user_message)
        self.message = message or self.user_message
        #: Internal detail for local debug logs only. Never sent to the model.
        self.debug_detail = debug_detail


class ModelUnavailable(HarnessError):
    user_message = "The model server is not reachable."


class ModelProtocolError(HarnessError):
    user_message = "The model server returned an unexpected response."


class InvalidToolCall(HarnessError):
    user_message = "The model requested an invalid tool call."


class ToolNotFound(HarnessError):
    user_message = "The requested tool is not available."


class ToolValidationError(HarnessError):
    user_message = "The tool call arguments are invalid."


class PermissionDenied(HarnessError):
    user_message = "The action was denied by policy."


class ApprovalTimeout(HarnessError):
    user_message = "No approval decision was received in time."


class SandboxUnavailable(HarnessError):
    user_message = "The sandbox is unavailable; the action was blocked."


class SandboxExecutionError(HarnessError):
    user_message = "The sandboxed command failed to execute."


class ToolTimeout(HarnessError):
    user_message = "The tool exceeded its time limit."


class ToolOutputLimitExceeded(HarnessError):
    user_message = "The tool output exceeded the configured limit."


class WorkspaceViolation(HarnessError):
    user_message = "The path is outside the authorized workspace."


class SkillLoadError(HarnessError):
    user_message = "The skill could not be loaded."


class StorageError(HarnessError):
    user_message = "Local storage operation failed."


class AgentStepLimitExceeded(HarnessError):
    user_message = "The agent reached its step or tool-call limit."


class AgentCancelled(HarnessError):
    user_message = "The agent run was cancelled."


class ConfigError(HarnessError):
    user_message = "The configuration is invalid."