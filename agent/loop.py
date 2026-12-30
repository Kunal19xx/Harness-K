"""Agent orchestration (spec §6.3, §8).

One turn runs from user input to a final assistant response: build
context, stream a model request with enabled tool specs, validate
structured tool calls, evaluate the permission policy, execute allowed
calls with bounded results, append them, and continue until a final
response or a stopping condition.  Text that merely resembles a tool
call is never executed; only structured calls from the provider are.

UI events are emitted incrementally through ``emit`` (model deltas, tool
activity, step counters).  Cancellation is cooperative: ``cancel_event``
stops model streaming between chunks and is honoured by tools and
between steps.  Intermediate assistant/tool messages are appended to
``session.messages``; persisting them is the caller's job (the UI saves
after the turn).
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

if TYPE_CHECKING:  # pragma: no cover - typing only
    from config_loader.loader import SandboxConfig, ToolsConfig
    from memory.manager import MemoryStore
    from sandbox.bubblewrap import SandboxCheck

from agent.context import build_model_messages
from agent.prompts import (
    PROMPTS_DIR,
    NoteContext,
    SkillContext,
    compose_system_prompt,
    load_prompt,
)
from agent.state import (
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_EXECUTING_TOOL,
    STATUS_FAILED,
    STATUS_THINKING,
    STOP_COMPLETE,
    STOP_CONTINUE,
    STOP_STOP,
    STOP_SUMMARIZE,
    AgentConfig,
    AgentResult,
    AgentState,
    StopDecision,
)
from errors import ModelProtocolError, ModelUnavailable
from skills.discovery import discover_skills, rank_skills
from skills.loader import load_selected_skills

logger = logging.getLogger(__name__)

#: How many skills ``[skills].auto_select`` may pick per turn (prompt bound).
_AUTO_SELECT_LIMIT = 3
from model.client import assemble_response, stream_chat_completion
from model.schemas import ChatMessage, ModelEvent, ModelEventKind, ModelResponse
from permissions.approval import request_approval
from permissions.policy import (
    DECISION_ALLOW,
    DECISION_ASK,
    DECISION_DENY,
    PermissionDecision,
    PermissionPolicy,
    RiskLevel,
    ToolAction,
    classify_tool_action,
    evaluate_permission,
    record_audit_event,
    scrub_secrets,
)
from storage.sessions import Session
from tools.editing import default_editing_tools
from tools.filesystem import default_filesystem_tools
# P-11: tools.browser and tools.http are imported lazily inside
# default_registry — they pull in heavy/optional dependencies and must not
# cost import time when [tools].http / [tools].browser are off.
from tools.protocol import ToolCall, ToolContext, ToolResult
from tools.registry import (
    ToolRegistry,
    get_model_tool_specs,
    register_tool,
    validate_tool_arguments,
)
from tools.terminal import default_terminal_tools

# Emitted to the UI: model stream events, tool activity, step counters.
EventCallback = Callable[[object], None]

# Process-level registry of running turns for :func:`cancel_agent_run`.
_ACTIVE_RUNS: dict[str, asyncio.Event] = {}

# Transient error codes retried at most once for read-only tools.
_RETRYABLE_READ_CODES = frozenset({"timeout", "io_error"})

_RISK_ORDER = {"low": 0, "medium": 1, "high": 2}

#: M-03: system note appended to the final tools-disabled request when the
#: step limit is reached.  It asks for a progress summary instead of letting
#: the turn fail with the model mid-thought.
_SUMMARY_NOTE = (
    "[system note] The configured step limit has been reached.  Tools are "
    "disabled for this final request: do not attempt any further tool "
    "calls.  Summarize the progress made so far, the results obtained, and "
    "what remains for the user."
)


@dataclass(slots=True)
class ToolActivity:
    """UI-facing status of one tool call."""

    tool_call_id: str
    name: str
    arguments_preview: str
    status: str = "running"  # running | ok | error | denied
    elapsed_seconds: float | None = None
    error: str | None = None


@dataclass(slots=True)
class AgentStep:
    """UI-facing loop counters."""

    step: int
    tool_calls: int


def default_registry(tools_config: "ToolsConfig | None" = None) -> ToolRegistry:
    """Registry with the read-only filesystem tools (step 2), the
    sandboxed terminal tool (step 3), the file modification tools
    (step 4), and — when enabled in ``[tools]`` — the HTTP (step 6)
    and browser (step 6) tools.

    Registering a tool makes it *available*; whether the model actually sees
    it is decided by ``config.enabled_tools`` (derived from the ``[tools]``
    config in the UI).  ``run_command`` fails closed when the sandbox is
    unavailable, so registering it is safe.  The editing tools are medium
    risk: the permission policy routes them through approval in ``ask``
    mode, and each exposes a diff ``preview_change`` for the prompt.

    ``tools_config`` defaults to the stock :class:`ToolsConfig` (http and
    browser off), so a bare ``default_registry()`` never exposes network
    tools to headless callers that did not opt in.
    """
    from config_loader.loader import ToolsConfig

    cfg = tools_config if tools_config is not None else ToolsConfig()
    registry = ToolRegistry()
    for tool in default_filesystem_tools():
        register_tool(registry, tool)
    for tool in default_terminal_tools():
        register_tool(registry, tool)
    for tool in default_editing_tools():
        register_tool(registry, tool)
    if cfg.http:
        # P-11: lazy import — only when the flag is on.
        from tools.http import default_http_tools

        for tool in default_http_tools():
            register_tool(registry, tool)
    if cfg.browser:
        # P-11: lazy import — only when the flag is on.
        from tools.browser import default_browser_tools

        for tool in default_browser_tools():
            register_tool(registry, tool)
    return registry


async def cancel_agent_run(run_id: str, reason: str = "user_cancelled") -> bool:
    """Request cancellation of a running turn.  Cooperative first; the run
    stops model streaming and active tools on its next check.  Returns
    whether a matching run was found.
    """
    del reason  # recorded by the caller (audit); cancellation itself is the event
    event = _ACTIVE_RUNS.get(run_id)
    if event is None:
        return False
    event.set()
    return True


def should_continue(state: AgentState, config: AgentConfig, response: ModelResponse) -> StopDecision:
    """Decide whether the agent may continue, has completed, or must stop
    due to a configured limit or invalid response.
    """
    if not response.tool_calls:
        return StopDecision(STOP_COMPLETE)
    if state.step >= config.max_steps:
        # M-03: the limit was reached while the model still wants tools.
        # Rather than failing the turn (the final step could never run the
        # tools and the model got no chance to summarize), the loop makes
        # one last request with tools disabled and a summary note.
        return StopDecision(STOP_SUMMARIZE, f"max_steps ({config.max_steps}) reached")
    if state.tool_calls + len(response.tool_calls) > config.max_tool_calls:
        return StopDecision(STOP_STOP, f"max_tool_calls ({config.max_tool_calls}) reached")
    return StopDecision(STOP_CONTINUE)


def _fail(call: ToolCall, message: str, code: str) -> ToolResult:
    return ToolResult(
        tool_call_id=call.id, name=call.name, content=message, ok=False, error_code=code
    )


def _preview_arguments(call: ToolCall) -> str:
    try:
        text = json.dumps(call.arguments, sort_keys=True, default=str)
    except (TypeError, ValueError):
        text = str(call.arguments)
    return text[:160]


def _effective_risk(call: ToolCall, registry: ToolRegistry) -> RiskLevel:
    """Spec risk of the registered tool, raised by the deterministic
    name-based classifier.  The model cannot lower either.
    """
    tool = registry.get(call.name)
    spec_risk = tool.spec().risk if tool is not None else "high"
    classified = classify_tool_action(call.name, call.arguments)
    return spec_risk if _RISK_ORDER[spec_risk] >= _RISK_ORDER[classified] else classified


def _policy_from_config(config: AgentConfig, registry: ToolRegistry) -> PermissionPolicy:
    return PermissionPolicy(
        approval_mode=config.approval_mode,
        known_tools=frozenset(registry.names()),
    )


def _finalize_tool_results(results: list[ToolResult], context: ToolContext) -> list[ToolResult]:
    """Redact secrets and apply the central per-result output cap.

    Redaction (spec §14) runs first, on full content, so a credential shape
    cannot survive by being split across the truncation boundary.  The cap
    (review #30) then bounds each result and — review finding #3 — sets
    ``truncated`` so the UI and message metadata agree with what was
    actually cut.  ``max_tool_output_chars`` is only honoured by the
    terminal and http tools today; centralising it here bounds every tool
    result (read_file/list/search and any future tool) too.
    """
    max_chars = int(context.extra.get("max_output_chars") or 0)
    for result in results:
        # High-precision credential shapes only (keyvalue=False): the broad
        # key/value heuristic corrupts code the model may copy back into a
        # file.  Audit records apply that shape separately.
        result.content = scrub_secrets(result.content)
        if max_chars > 0 and len(result.content) > max_chars:
            result.content = (
                result.content[:max_chars]
                + f"\n\n[truncated: tool output exceeded {max_chars} characters]"
            )
            result.truncated = True
    return results


async def execute_tool_calls(
    calls: Sequence[ToolCall],
    registry: ToolRegistry,
    policy: PermissionPolicy,
    max_parallel: int = 1,
    timeout_seconds: float | None = None,
    context: ToolContext | None = None,
    emit: EventCallback | None = None,
    approval_timeout_seconds: float = 120.0,
) -> list[ToolResult]:
    """Validate and execute a batch of model-requested calls.

    Permission checks run before execution.  Default is sequential;
    parallel execution is only used for tools explicitly marked
    ``parallel_safe``.  Original call order is preserved.  Tool
    exceptions become structured errors without stack traces.

    ``timeout_seconds``, ``context``, and ``emit`` are documented
    extensions to the spec §6.3 signature (the spec signature has no way
    to pass per-run context or UI events).
    """
    if context is None:
        context = ToolContext(session_id="", workspace=Path.cwd())
    results: list[ToolResult | None] = [None] * len(calls)

    # ---- prepare: lookup, validation, policy ----
    executable: list[tuple[int, ToolCall, object, dict]] = []
    for index, call in enumerate(calls):
        tool = registry.get(call.name)
        if tool is None:
            record_audit_event(
                ToolAction(tool_name=call.name, arguments=call.arguments, risk="high"),
                PermissionDecision(DECISION_DENY, "unknown tool"),
            )
            results[index] = _fail(call, f"unknown tool: {call.name}", "unknown_tool")
            if emit is not None:
                emit(ToolActivity(call.id, call.name, _preview_arguments(call), "denied", error="unknown tool"))
            continue
        spec = tool.spec()
        validated = validate_tool_arguments(spec, call.arguments)
        if not validated.ok:
            results[index] = _fail(
                call, "invalid arguments: " + "; ".join(validated.errors), "invalid_arguments"
            )
            if emit is not None:
                emit(
                    ToolActivity(
                        call.id, call.name, _preview_arguments(call), "denied", error="invalid arguments"
                    )
                )
            continue
        action = ToolAction(
            tool_name=call.name,
            arguments=call.arguments,
            risk=_effective_risk(call, registry),
        )
        decision = evaluate_permission(action, policy)
        if decision.decision == DECISION_DENY:
            record_audit_event(action, decision)
            results[index] = _fail(call, f"denied by policy: {decision.reason}", "denied")
            if emit is not None:
                emit(ToolActivity(call.id, call.name, _preview_arguments(call), "denied", error=decision.reason))
            continue
        if decision.decision == DECISION_ASK:
            # Present the exact action to the user and await an explicit
            # decision (spec §6.12).  Timeout or denial fails the call; only
            # an explicit approval proceeds.  Approval is per-action and is
            # never inferred from unrelated previous actions.
            # Step 4: tools may supply a bounded diff preview (display-only,
            # derived from the exact arguments); a failed preview never
            # blocks the approval.
            preview_text: str | None = None
            try:
                preview_text = await tool.preview_change(validated.arguments, context)
            except Exception:  # noqa: BLE001 — preview is best-effort
                preview_text = None
            # Review #20: bind the approval to the file state, not just the
            # arguments.  Capture a fingerprint of the state the call would
            # modify at preview time and re-check it right after approval;
            # if it changed, the displayed diff is stale and the call fails
            # instead of writing over the user's new content.
            state_fp: str | None = None
            try:
                state_fp = await tool.state_fingerprint(validated.arguments, context)
            except Exception:  # noqa: BLE001 — fingerprinting is best-effort
                state_fp = None
            # Review #2: a tool that binds state (write/edit/patch) must have a
            # fingerprint; if it could not be obtained, fail closed rather than
            # write over unverified state.  A None fingerprint is benign only
            # for tools that do not bind (state_binding False).
            if state_fp is None and tool.state_binding:
                record_audit_event(
                    action,
                    PermissionDecision(DECISION_DENY, "file state could not be verified"),
                )
                results[index] = _fail(
                    call,
                    "could not verify the file state for this approval; retry",
                    "state_unverified",
                )
                if emit is not None:
                    emit(
                        ToolActivity(
                            call.id, call.name, _preview_arguments(call), "denied",
                            error="could not verify file state",
                        )
                    )
                continue
            if emit is not None:
                emit(
                    ToolActivity(
                        call.id, call.name, _preview_arguments(call), "awaiting_approval"
                    )
                )
            approval = await request_approval(
                action,
                decision.reason,
                approval_timeout_seconds,
                cancel_event=context.cancel_event,
                preview=preview_text,
            )
            if approval.approved:
                if state_fp is not None:
                    try:
                        current_fp = await tool.state_fingerprint(validated.arguments, context)
                    except Exception:  # noqa: BLE001 — best-effort
                        current_fp = None
                    if current_fp is not None and current_fp != state_fp:
                        record_audit_event(
                            action,
                            PermissionDecision(DECISION_DENY, "file state changed after approval"),
                        )
                        results[index] = _fail(
                            call,
                            "the file changed since the approval preview; "
                            "review the current state and retry",
                            "state_changed",
                        )
                        if emit is not None:
                            emit(
                                ToolActivity(
                                    call.id,
                                    call.name,
                                    _preview_arguments(call),
                                    "denied",
                                    error="file state changed since approval",
                                )
                            )
                        continue
                record_audit_event(action, PermissionDecision(DECISION_ALLOW, "approved by user"))
                exec_args = dict(validated.arguments)
                exec_args["_call_id"] = call.id
                # Review #1: hand the approved fingerprint to the tool so it
                # re-verifies immediately before writing (TOCTOU shrink).
                if state_fp is not None:
                    exec_args["_expect_fp"] = state_fp
                executable.append((index, call, tool, exec_args))
            else:
                code = "approval_timeout" if approval.timed_out else "approval_denied"
                record_audit_event(action, PermissionDecision(DECISION_DENY, approval.reason))
                outcome = "timed out" if approval.timed_out else "denied"
                results[index] = _fail(call, f"approval {outcome}: {approval.reason}", code)
                if emit is not None:
                    emit(
                        ToolActivity(
                            call.id, call.name, _preview_arguments(call), "denied", error=approval.reason
                        )
                    )
            continue
        exec_args = dict(validated.arguments)
        exec_args["_call_id"] = call.id
        executable.append((index, call, tool, exec_args))

    if not executable:
        return _finalize_tool_results([r for r in results if r is not None], context)

    async def run_one(index: int, call: ToolCall, tool, exec_args: dict) -> None:
        if emit is not None:
            emit(ToolActivity(call.id, call.name, _preview_arguments(call), "running"))
        started = time.monotonic()
        result = await _execute_with_retry(
            call, tool, exec_args, context, timeout_seconds
        )
        elapsed = time.monotonic() - started
        result.tool_call_id = call.id
        result.name = call.name
        status = "ok" if result.ok else ("denied" if result.error_code == "denied" else "error")
        if emit is not None:
            emit(
                ToolActivity(
                    call.id,
                    call.name,
                    _preview_arguments(call),
                    status,
                    elapsed_seconds=elapsed,
                    error=result.content[:200] if not result.ok else None,
                )
            )
        record_audit_event(
            ToolAction(tool_name=call.name, arguments=call.arguments, risk=_effective_risk(call, registry)),
            PermissionDecision(DECISION_ALLOW, "allowed"),
            result,
        )
        results[index] = result

    use_parallel = (
        len(executable) > 1
        and max_parallel > 1
        and all(tool.spec().parallel_safe for (_, _, tool, _) in executable)
    )
    if use_parallel:
        semaphore = asyncio.Semaphore(max(1, max_parallel))

        async def guarded(item) -> None:
            async with semaphore:
                await run_one(*item)

        await asyncio.gather(*(guarded(item) for item in executable))
    else:
        for item in executable:
            await run_one(*item)

    return _finalize_tool_results([r for r in results if r is not None], context)


async def _execute_with_retry(call, tool, exec_args, context, timeout_seconds) -> ToolResult:
    """Execute one tool call; retry transient read-only failures once."""
    attempts = 2 if tool.spec().risk == "low" else 1
    result: ToolResult | None = None
    for attempt in range(attempts):
        if context.cancel_event is not None and context.cancel_event.is_set():
            return _fail(call, "cancelled", "cancelled")
        try:
            if timeout_seconds:
                result = await asyncio.wait_for(
                    tool.execute(exec_args, context), timeout=timeout_seconds
                )
            else:
                result = await tool.execute(exec_args, context)
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            result = _fail(call, f"tool timed out after {timeout_seconds}s", "timeout")
        except ModelProtocolError as exc:
            result = _fail(call, f"protocol error: {exc.user_message}", "protocol_error")
        except Exception:  # noqa: BLE001 — never leak stack traces to the model
            result = _fail(call, "tool execution failed", "tool_error")
        if result.ok or result.error_code not in _RETRYABLE_READ_CODES:
            return result
    return result


def _assistant_metadata(response: ModelResponse) -> dict:
    metadata: dict = {"thinking": response.reasoning}
    if response.tool_calls:
        metadata["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": json.dumps(c.arguments, default=str)},
            }
            for c in response.tool_calls
        ]
    return metadata


def _close_open_tool_calls(session: Session, reason: str) -> None:
    """Give every trailing assistant ``tool_calls`` a matching tool result.

    A turn that stops (step/tool limits, repeat guard) *after* the assistant
    message was appended but *before* tool results would otherwise leave an
    assistant message with unanswered ``tool_calls``.  Providers reject that
    shape on the next request, poisoning the session.  This appends a
    synthetic, explicitly-cancelled tool result for every call that lacks
    one, so the persisted history stays coherent.  No-op when every trailing
    call is already answered (e.g. the aggregate-output stop, which runs
    after results were appended).
    """
    messages = session.messages
    if not messages or messages[-1].role not in ("assistant", "tool"):
        return  # a user/system message ends any open group
    idx = len(messages) - 1
    while idx >= 0 and messages[idx].role == "tool":
        idx -= 1
    if idx < 0 or messages[idx].role != "assistant":
        return
    calls = messages[idx].metadata.get("tool_calls") if messages[idx].metadata else None
    if not calls:
        return
    answered = {
        m.tool_call_id for m in messages[idx + 1 :] if m.role == "tool" and m.tool_call_id
    }
    for call in calls:
        if not isinstance(call, dict):
            continue
        call_id = call.get("id")
        if not call_id or call_id in answered:
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        session.messages.append(
            ChatMessage.create(
                "tool",
                f"[no result: the turn stopped before this call ran ({reason})]",
                tool_call_id=call_id,
                metadata={
                    "name": function.get("name", "?"),
                    "ok": False,
                    "error_code": "cancelled",
                    "synthetic": True,
                },
            )
        )


def _skill_contexts(
    config: AgentConfig,
    user_input: str,
    skill_roots: Sequence[Path] | None,
    auto_select: bool,
) -> list[SkillContext]:
    """Resolve the skills selected for this turn (spec §6.11, §16 Phase 5).

    Explicit ``config.enabled_skills`` wins.  When none are selected and
    ``auto_select`` is on, the top lexical matches for the user input are
    used (bounded by ``_AUTO_SELECT_LIMIT``).  Disabled manifests are
    filtered out before ranking so they cannot consume auto-select
    slots.  Skills that fail to load degrade to logged diagnostics —
    they never fail the turn, and they never add tools (suggestion lists
    are display metadata only).
    """
    if not skill_roots:
        return []
    names = [n for n in config.enabled_skills if n.strip()]
    # L-04: one discovery pass per turn; the manifests are handed to the
    # loader instead of it rediscovering per skill.
    discovered_all = discover_skills(skill_roots)
    if not names and auto_select:
        discovered = [m for m in discovered_all if m.enabled]
        names = [m.name for m in rank_skills(user_input, discovered, limit=_AUTO_SELECT_LIMIT)]
    if not names:
        return []
    contexts, diagnostics = load_selected_skills(
        names, skill_roots, manifests=discovered_all
    )
    for diagnostic in diagnostics:
        logger.warning("skill: %s", diagnostic)
    return contexts


def _note_context(
    config: AgentConfig,
    user_input: str,
    tools_config: "ToolsConfig | None",
    memory_store: "MemoryStore | None",
) -> list[NoteContext]:
    """Retrieve bounded user-note context for this turn (spec §6.14).

    Gated by the ``[tools].memory`` toggle and the presence of a store;
    retrieval is bounded by ``config.max_memory_context_tokens`` and the
    results are labelled untrusted user content in the prompt (never
    policy).  Any retrieval failure degrades to no notes — memory must
    never fail the turn.
    """
    if memory_store is None:
        return []
    if tools_config is not None and not tools_config.memory:
        return []
    try:
        from memory.retrieval import build_memory_context

        snippets = build_memory_context(
            memory_store, user_input, token_budget=config.max_memory_context_tokens
        )
        return [
            NoteContext(
                title=snippet.title,
                snippet=snippet.snippet,
                source_id=snippet.note_id,
                tags=snippet.tags,
            )
            for snippet in snippets
        ]
    except Exception as exc:  # degrade, never fail the turn over memory
        logger.warning("memory: retrieval failed: %s", exc)
        return []


def _system_prompt_for(
    config: AgentConfig,
    session: Session,
    tool_names: Sequence[str],
    skill_context: Sequence[SkillContext] = (),
) -> str:
    def _load(name: str) -> str:
        try:
            return load_prompt(PROMPTS_DIR / name)
        except OSError:
            return ""

    safety = _load("safety.md")
    tool_contract = _load("agent.md") if tool_names else ""
    user_prompt = session.settings.get("system") or None
    base = user_prompt if user_prompt else _load("default.md")
    return compose_system_prompt(
        base_prompt=base or "",
        user_prompt=None,
        skill_context=skill_context,
        safety_policy=safety,
        tool_contract=tool_contract,
    )


async def run_agent(
    session: Session,
    user_input: str,
    config: AgentConfig,
    emit: EventCallback,
    cancel_event: asyncio.Event,
    policy: PermissionPolicy | None = None,
    workspace: Path | None = None,
    sandbox_config: "SandboxConfig | None" = None,
    skill_roots: Sequence[Path] | None = None,
    skill_auto_select: bool = False,
    tools_config: "ToolsConfig | None" = None,
    memory_store: "MemoryStore | None" = None,
    sandbox_check: "SandboxCheck | None" = None,
    write_denylist: Sequence[str] | None = None,
    read_roots: Sequence[Path] | None = None,
    write_roots: Sequence[Path] | None = None,
) -> AgentResult:
    """Run one agent turn from user input to final assistant response.

    ``policy``, ``workspace``, ``sandbox_config``, ``skill_roots``,
    ``skill_auto_select``, ``tools_config``, ``memory_store``,
    ``sandbox_check``, ``write_denylist``, ``read_roots`` and ``write_roots``
    are documented extensions to the spec §6.3 signature (permission knobs,
    the authorized root, sandbox profile selection, skill-root
    configuration, the ``[tools]`` group toggles, the user-managed note
    store, the application's sandbox capability probe, the H-07 write deny
    list, and the §6 extra read/write roots cannot be derived from
    :class:`AgentConfig` alone).
    """
    state = AgentState.start(session.id)
    _ACTIVE_RUNS[state.run_id] = cancel_event
    turn_resources: dict = {}
    try:
        return await _run_turn(
            session, user_input, config, emit, cancel_event, state, policy, workspace,
            sandbox_config, skill_roots, skill_auto_select, tools_config, turn_resources,
            memory_store, sandbox_check, write_denylist, read_roots, write_roots,
        )
    finally:
        _ACTIVE_RUNS.pop(state.run_id, None)
        await _release_turn_resources(turn_resources)


async def _release_turn_resources(resources: dict) -> None:
    """Close per-turn network resources (step 6).

    The shared HTTP client and the browser worker are cached on the
    turn's ``ToolContext`` so repeated calls in one turn reuse them
    (bounded connection pool / single headless page).  Nothing may
    survive the turn: RAM discipline means no idle pools or browser
    processes between turns.
    """
    context = resources.get("context")
    if context is None:
        return
    client = context.extra.pop("http_client", None)
    if client is not None:
        try:
            await client.aclose()
        except Exception:  # best-effort teardown
            pass
    worker = context.extra.pop("browser_worker", None)
    if worker is None:
        return
    try:
        await worker.close()
    except Exception:  # best-effort teardown
        pass


async def _run_turn(
    session: Session,
    user_input: str,
    config: AgentConfig,
    emit: EventCallback,
    cancel_event: asyncio.Event,
    state: AgentState,
    policy: PermissionPolicy | None,
    workspace: Path | None,
    sandbox_config: "SandboxConfig | None" = None,
    skill_roots: Sequence[Path] | None = None,
    skill_auto_select: bool = False,
    tools_config: "ToolsConfig | None" = None,
    turn_resources: dict | None = None,
    memory_store: "MemoryStore | None" = None,
    sandbox_check: "SandboxCheck | None" = None,
    write_denylist: Sequence[str] | None = None,
    read_roots: Sequence[Path] | None = None,
    write_roots: Sequence[Path] | None = None,
) -> AgentResult:
    registry = default_registry(tools_config)
    if policy is None:
        policy = _policy_from_config(config, registry)
    workspace = Path(workspace) if workspace is not None else Path.cwd()
    context = ToolContext(
        session_id=session.id,
        workspace=workspace,
        cancel_event=cancel_event,
        # §6: extra directories for the file tools (empty by default).
        read_roots=tuple(read_roots) if read_roots else (),
        write_roots=tuple(write_roots) if write_roots else (),
    )
    if turn_resources is not None:
        turn_resources["context"] = context
    # Sandbox knobs for the terminal tool (spec §6.7/§9).  The tool fails
    # closed on an unknown profile or an unavailable sandbox, so these only
    # widen what is permitted, never narrow safety.
    context.extra["max_output_chars"] = config.max_tool_output_chars
    allowed_profiles = ["workspace"]
    if sandbox_config is not None and getattr(sandbox_config, "network", False):
        allowed_profiles.append("workspace-network")
    # §7: the python-family profiles stay out of the allowlist until the
    # user explicitly enables [sandbox].python_profile.
    if sandbox_config is not None and getattr(sandbox_config, "python_profile", False):
        allowed_profiles.extend(["workspace-python", "workspace-gpu"])
    context.extra["allowed_profiles"] = tuple(allowed_profiles)
    # M-07: [sandbox].default_profile decides the profile a shell uses when
    # the model does not name one; the allowlist above is still the gate.
    context.extra["sandbox_default_profile"] = (
        str(getattr(sandbox_config, "default_profile", "workspace") or "workspace")
        if sandbox_config is not None
        else "workspace"
    )
    # §7 step 3: extra sandbox roots for the terminal tool, from the
    # harness config (never model arguments).  read_roots are bound
    # read-only; write_roots only when [sandbox].bind_write_roots is on.
    context.extra["sandbox_ro_roots"] = tuple(read_roots) if read_roots else ()
    context.extra["sandbox_rw_roots"] = (
        tuple(write_roots)
        if write_roots
        and sandbox_config is not None
        and getattr(sandbox_config, "bind_write_roots", False)
        else ()
    )
    # [sandbox].path_roots / [sandbox].ld_roots: directories bound
    # read-only into the sandbox and prepended to its PATH / LD_LIBRARY_PATH
    # (user venv bin, CUDA/oneAPI library dirs).  Configuration only —
    # never model arguments.
    context.extra["sandbox_path_roots"] = (
        tuple(getattr(sandbox_config, "path_roots", ()) or ())
        if sandbox_config is not None
        else ()
    )
    context.extra["sandbox_ld_roots"] = (
        tuple(getattr(sandbox_config, "ld_roots", ()) or ())
        if sandbox_config is not None
        else ()
    )
    # H-07: <workspace>/.git/hooks and .git/config are bound read-only
    # inside the sandbox over the writable workspace bind
    # ([sandbox].protect_git, default true).
    context.extra["sandbox_protect_git"] = (
        bool(getattr(sandbox_config, "protect_git", True))
        if sandbox_config is not None
        else True
    )
    # Review #46: [sandbox].enabled is honored — disabling the sandbox
    # disables the terminal tool (fail closed; never host execution).
    context.extra["sandbox_enabled"] = (
        bool(getattr(sandbox_config, "enabled", True)) if sandbox_config is not None else True
    )
    # Review #44: when the application probes sandbox capability at startup,
    # its result is the single source of truth for this turn; the terminal
    # tool's own cache remains only as a headless fallback.
    if sandbox_check is not None:
        context.extra["sandbox_check"] = sandbox_check
    # H-07: the write deny list for the editing tools.  None means "use the
    # built-in default" (the tools also fall back to it when the key is
    # absent, so headless callers keep the safe default).
    if write_denylist is not None:
        context.extra["write_denylist"] = tuple(write_denylist)

    # Ensure the user message is present exactly once (the UI may have
    # appended and persisted it already).
    last = session.messages[-1] if session.messages else None
    if not (last is not None and last.role == "user" and last.content == user_input):
        session.messages.append(ChatMessage.create("user", user_input))

    tool_names = [name for name in config.enabled_tools if registry.has(name)]
    specs = get_model_tool_specs(registry, set(tool_names)) or None
    # Review #31: serialized tool schemas ride along with every request,
    # so their size is reserved from the context budget in compaction.
    tool_specs_chars = sum(len(json.dumps(spec, default=str)) for spec in specs) if specs else 0
    skill_context = _skill_contexts(config, user_input, skill_roots, skill_auto_select)
    note_context = _note_context(config, user_input, tools_config, memory_store)
    system_prompt = _system_prompt_for(config, session, tool_names, skill_context)
    temperature = session.settings.get("temp")
    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool):
        temperature = None

    aggregate_chars = 0
    repeat_counts: dict[str, int] = {}
    warned_repeat_keys: set[str] = set()
    # M-03: when the step limit is reached with tools still requested, the
    # loop makes one final tools-disabled request for a progress summary.
    summarize_request = False
    summarize_warning: str | None = None

    while True:
        if cancel_event.is_set():
            state.status = STATUS_CANCELLED
            return AgentResult(
                run_id=state.run_id,
                session_id=session.id,
                status=STATUS_CANCELLED,
                steps=state.step,
                tool_calls=state.tool_calls,
                error="cancelled",
            )

        if not summarize_request:
            state.step += 1
            if emit is not None:
                emit(AgentStep(state.step, state.tool_calls))
        state.status = STATUS_THINKING

        model_messages = build_model_messages(
            session,
            system_prompt,
            budget=config.max_context_tokens,
            tool_specs_chars=tool_specs_chars,
            note_context=note_context,
        )
        request_tools = specs
        if summarize_request:
            # M-03: the final request carries no tools and appends a system
            # note asking the model to summarize progress instead of
            # requesting more tools.
            model_messages = [*model_messages, ChatMessage.create("system", _SUMMARY_NOTE)]
            request_tools = None
        stream_events: list[ModelEvent] = []
        usage: dict = {}
        timings: dict = {}
        error_text = ""
        try:
            async for event in stream_chat_completion(
                model_messages,
                model=session.model or "",
                temperature=temperature,
                tools=request_tools,
                stop_event=cancel_event,
            ):
                if emit is not None:
                    emit(event)
                if event.kind == ModelEventKind.ERROR:
                    error_text = event.error or "server error"
                    break
                stream_events.append(event)
                if event.kind == ModelEventKind.USAGE:
                    usage = event.usage or {}
                elif event.kind == ModelEventKind.TIMING:
                    timings = event.timing or {}
        except asyncio.CancelledError:
            state.status = STATUS_CANCELLED
            return AgentResult(
                run_id=state.run_id,
                session_id=session.id,
                status=STATUS_CANCELLED,
                steps=state.step,
                tool_calls=state.tool_calls,
                error="cancelled",
            )
        except ModelUnavailable as exc:
            state.status = STATUS_FAILED
            state.last_error = exc.user_message
            return AgentResult(
                run_id=state.run_id,
                session_id=session.id,
                status=STATUS_FAILED,
                steps=state.step,
                tool_calls=state.tool_calls,
                error=exc.user_message,
            )
        except ModelProtocolError as exc:
            state.status = STATUS_FAILED
            state.last_error = exc.user_message
            return AgentResult(
                run_id=state.run_id,
                session_id=session.id,
                status=STATUS_FAILED,
                steps=state.step,
                tool_calls=state.tool_calls,
                error=exc.user_message,
            )

        if error_text:
            state.status = STATUS_FAILED
            state.last_error = error_text
            return AgentResult(
                run_id=state.run_id,
                session_id=session.id,
                status=STATUS_FAILED,
                steps=state.step,
                tool_calls=state.tool_calls,
                error=error_text,
            )

        try:
            response = assemble_response(stream_events)
        except ModelProtocolError as exc:
            state.status = STATUS_FAILED
            state.last_error = exc.user_message
            return AgentResult(
                run_id=state.run_id,
                session_id=session.id,
                status=STATUS_FAILED,
                steps=state.step,
                tool_calls=state.tool_calls,
                error=exc.user_message,
            )

        # Record the assistant turn (content, reasoning metadata, and any
        # structured tool calls) so provider history stays coherent.
        session.messages.append(
            ChatMessage.create("assistant", response.content, metadata=_assistant_metadata(response))
        )

        if summarize_request:
            # M-03: the summary answer ends the turn as completed-with-
            # warning.  Tools were disabled for this request; any tool calls
            # the model still emitted are ignored and closed so the
            # persisted history stays provider-valid.
            if response.tool_calls:
                _close_open_tool_calls(
                    session, "step limit reached; summary request has no tools"
                )
            state.status = STATUS_COMPLETED
            return AgentResult(
                run_id=state.run_id,
                session_id=session.id,
                status=STATUS_COMPLETED,
                content=response.content,
                steps=state.step,
                tool_calls=state.tool_calls,
                warning=summarize_warning,
            )

        decision = should_continue(state, config, response)
        if decision.action == STOP_COMPLETE:
            state.status = STATUS_COMPLETED
            return AgentResult(
                run_id=state.run_id,
                session_id=session.id,
                status=STATUS_COMPLETED,
                content=response.content,
                steps=state.step,
                tool_calls=state.tool_calls,
            )
        if decision.action == STOP_STOP:
            _close_open_tool_calls(session, decision.reason)
            state.status = STATUS_FAILED
            state.last_error = decision.reason
            return AgentResult(
                run_id=state.run_id,
                session_id=session.id,
                status=STATUS_FAILED,
                steps=state.step,
                tool_calls=state.tool_calls,
                error=decision.reason,
            )
        if decision.action == STOP_SUMMARIZE:
            # M-03: the tool calls requested at the limit are not executed;
            # close them so the history stays coherent, then make one final
            # tools-disabled request for a progress summary.
            _close_open_tool_calls(session, decision.reason or "step limit reached")
            summarize_request = True
            summarize_warning = decision.reason or "step limit reached"
            continue

        # ---- execute allowed tool calls ----
        state.status = STATUS_EXECUTING_TOOL
        calls = response.tool_calls

        # M-02: the first identical-call violation hands the model a
        # synthetic tool error ("change approach") instead of killing the
        # turn; only repeating the call *again* after that warning fails the
        # turn.  Legitimate repeats (e.g. reading a file after editing it)
        # are not punished: a successful state-changing call resets the
        # counters below.
        stop_reason = ""
        synthetic: dict[str, ToolResult] = {}
        for call in calls:
            key = call.name + "\x00" + json.dumps(call.arguments, sort_keys=True, default=str)
            repeat_counts[key] = repeat_counts.get(key, 0) + 1
            if repeat_counts[key] <= config.max_repeated_identical_calls:
                continue
            if key in warned_repeat_keys:
                stop_reason = (
                    f"repeated identical call to {call.name} exceeds the limit "
                    f"({config.max_repeated_identical_calls})"
                )
                break
            warned_repeat_keys.add(key)
            synthetic[call.id] = _fail(
                call,
                f"identical call to {call.name} was repeated more than "
                f"{config.max_repeated_identical_calls} time(s) and was NOT executed. "
                "Change approach or vary the arguments; repeating it again ends the turn.",
                "repeated_call",
            )
        if stop_reason:
            _close_open_tool_calls(session, stop_reason)
            state.status = STATUS_FAILED
            state.last_error = stop_reason
            return AgentResult(
                run_id=state.run_id,
                session_id=session.id,
                status=STATUS_FAILED,
                steps=state.step,
                tool_calls=state.tool_calls,
                error=stop_reason,
            )

        executable = [c for c in calls if c.id not in synthetic]
        results: list[ToolResult] = []
        if executable:
            try:
                results = await execute_tool_calls(
                    executable,
                    registry,
                    policy,
                    max_parallel=config.max_parallel_tools,
                    timeout_seconds=config.tool_timeout_seconds,
                    context=context,
                    emit=emit,
                    approval_timeout_seconds=config.approval_timeout_seconds,
                )
            except asyncio.CancelledError:
                # Review #5/#40: cancelling mid-tool-batch — including while an
                # approval is pending — must not leave the assistant's
                # tool_calls unanswered in the session (providers reject that
                # shape).  Close the group, then propagate: the UI treats a
                # cancelled run as "stopped".
                _close_open_tool_calls(session, "cancelled by user")
                state.status = STATUS_CANCELLED
                raise
        state.tool_calls += len(executable)

        # M-02: a successful state-changing (medium/high risk) tool call
        # proves progress — reset the identical-call counters so legitimate
        # repeats later in the turn are not punished.
        for result in results:
            spec = registry.spec(result.name)
            if (
                result.ok
                and spec is not None
                and _RISK_ORDER.get(spec.risk, 0) >= _RISK_ORDER["medium"]
            ):
                repeat_counts.clear()
                break

        # Merge synthetic and executed results back in the original call
        # order so every tool_call has exactly one matching tool message.
        by_id = {r.tool_call_id: r for r in results}
        for call in calls:
            result = synthetic.get(call.id)
            if result is None:
                result = by_id.get(call.id)
            if result is None:  # pragma: no cover — defensive only
                continue
            session.messages.append(
                ChatMessage.create(
                    "tool",
                    result.content,
                    tool_call_id=result.tool_call_id,
                    metadata={"name": result.name, "ok": result.ok, "error_code": result.error_code},
                )
            )
            aggregate_chars += len(result.content)

        if aggregate_chars > config.max_aggregate_tool_output_chars:
            # Review #11: report the concrete numbers so the user knows the
            # budget that was hit.  The turn's tool results stay in the
            # session; a summarize-then-answer retry is a larger follow-up.
            limit = config.max_aggregate_tool_output_chars
            detail = f"aggregate tool output limit reached ({aggregate_chars} > {limit} characters)"
            state.status = STATUS_FAILED
            state.last_error = detail
            return AgentResult(
                run_id=state.run_id,
                session_id=session.id,
                status=STATUS_FAILED,
                steps=state.step,
                tool_calls=state.tool_calls,
                error=detail,
            )