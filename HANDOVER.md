# Handover — local-agent harness

Snapshot at the end of **Step 2**. Read this first if you are picking the
work up cold.

- **Spec:** `local_agent_harness_spec.md` (repo root). This is the source
  of truth; section numbers below (`§n`) refer to it.
- **Repo:** `https://github.com/Kunal19xx/Harness-K.git`, branch `master`.
- **Last commit:** `730199f` — "Step 2: tool protocol + read-only tools + agent loop".
- **Test status:** `137 passed, 3 skipped` (skips are the opt-in live
  Basalt tests; see "Running tests" below).

---

## 1. Where we are

The build is split into **Step 0–7**, mapping to the spec's §16 phases.
Each step's tests must pass before the next capability is enabled.

| Step | Scope | Spec phase | Status |
|------|-------|-----------|--------|
| 0 | Scaffold, contracts (§5), errors (§13), config loader (§6.15/§12) | — | ✅ `fb897ec` |
| — | Flatten `local-agent/` → repo root, default port 8080→800 | — | ✅ `3be0b8a` |
| 1 | Stabilize chat: SSE client (§6.2), SQLite sessions (§6.13), lifecycle (§6.1), migrate `bchat.py` → `ui/`+`app/` | Phase 1 | ✅ `177167d` |
| 2 | Tool protocol + registry (§6.5), read-only FS tools (§6.6), agent loop (§6.3), Chat/Agent modes | Phase 2 | ✅ `730199f` |
| **3** | **Bubblewrap terminal: sandbox profiles (§6.8, §9), `run_command` (§6.7), approvals + audit (§6.12), adversarial isolation tests** | **Phase 3** | **← next** |
| 4 | File modification: `write_file`/`edit_file`/`apply_patch`, atomic writes, diff approval | Phase 4 | ⬜ |
| 5 | Skills + prompts: TOML manifests, ranking (§6.11), composition (§6.4/§10) | Phase 5 | ⬜ |
| 6 | Browser + HTTP (§6.9/§6.10), SSRF/redirect filtering | Phase 6 | ⬜ |
| 7 | Memory + FTS (§6.14), context compaction, UI polish, profiling | Phase 7 | ⬜ |

---

## 2. Repo layout (current)

Everything lives directly at the repo root (no `local-agent/` subdir).

```
main.py                  # TUI entry point
errors.py                # shared typed-error hierarchy (§13)
pyproject.toml           # pytest config (pythonpath=["."]), deps
README.md                # build-step checklist + documented deviations

config/
  settings.toml          # [model][app][agent][workspace][sandbox][permissions][skills][tools]
  permissions.toml       # documented default policy (§6.12)
  prompts/               # default.md, agent.md, safety.md (§10)

config_loader/loader.py  # AppConfig dataclasses + validation (§6.15/§12)
model/
  schemas.py             # ChatMessage, ModelEvent(Kind), ModelResponse, ModelTool, ModelInfo
  streaming.py           # SSE extract/iterate (§6.2)
  client.py              # pooled httpx client, stream_chat_completion, assemble_response
storage/
  database.py            # SQLite init, WAL, versioned migrations
  sessions.py            # SessionStore (sessions/messages), Session, SessionSummary
agent/
  state.py               # AgentConfig, AgentState, StopDecision, statuses (§5)
  loop.py                # run_agent, execute_tool_calls, should_continue, cancel_agent_run (§6.3/§8)
  prompts.py             # compose_system_prompt, load_prompt (§6.4/§10)
  context.py             # build_model_messages, estimate_message_tokens
tools/
  protocol.py            # ToolSpec, ToolCall, ToolResult, ToolContext, Tool base (§5)
  registry.py            # ToolRegistry, register_tool, validate_tool_arguments (§6.5)
  filesystem.py          # read_file, list_directory, search_files (§6.6)
permissions/
  policy.py              # classify_tool_action, evaluate_permission, audit log (§6.12)
ui/
  chat.py                # ChatApp (full bchat port + agent mode)
  messages.py            # UserMsg, SysMsg, AssistantMsg, ToolActivityMsg
  status.py              # format_status (status line)
app/
  application.py         # Services, Application, create/start/shutdown (§6.1)
  events.py              # StatusEvent, AgentActivityEvent, AgentStepEvent
sandbox/                 # ← EMPTY: Step 3 target (bubblewrap.py, profiles.py)
skills/                  # ← EMPTY: Step 5 target
memory/                  # ← EMPTY: Step 7 target
workspaces/              # default workspace root placeholder (.gitkeep)
tests/
  unit/                  # contracts, config, storage, streaming, model events,
                         # registry, filesystem tools, permissions policy
  integration/           # model client, UI smoke, agent loop, Basalt live (opt-in)
```

---

## 3. Key decisions & documented deviations

These are deliberate; see the "Documented deviations" section of
`README.md` for the user-facing version.

- **`errors.py` at root** for the typed-error hierarchy (§13 lists no
  module for them).
- **§5 contracts split into area modules** (`model/schemas.py`,
  `tools/protocol.py`, `agent/state.py`) per the spec's consolidation
  allowance (§3).
- **`AgentConfig` gains 3 optional §8-limit fields** with safe defaults:
  `max_aggregate_tool_output_chars`, `max_repeated_identical_calls`,
  `approval_timeout_seconds`. §5 field order/semantics unchanged.
- **`[permissions].approval_mode` is authoritative**, synced into
  `AgentConfig.approval_mode` at load.
- **Session-store free functions are `SessionStore` methods** (injected
  `Database`) to avoid global mutable state (§17).
- **`run_agent`/`execute_tool_calls` signatures are extended** with
  optional kwargs (`emit`, `policy`, `workspace`, `context`,
  `timeout_seconds`) so the loop can stream UI events and receive the
  policy + authorized root. Positional spec params are unchanged.
- **Approvals fail closed until Step 3:** actions that require approval
  currently return `approval_required` instead of blocking on a UI that
  does not exist yet. Step 3 adds `permissions/approval.py`
  (`request_approval`).
- **One shared pooled `httpx.AsyncClient`** in `model/client.py`;
  `set_http_client_factory()` lets tests inject transports.

---

## 4. Environment notes (important)

- **Python 3.14.10.** Venv at `.venv` created with
  `uv venv .venv --system-site-packages` (reuses system textual/rich/
  httpx/pytest/anyio). **No network/PyPI access** (DNS fails) — do not
  try to `pip install`; everything needed is already on the system.
- **No editable install.** pytest uses `pythonpath=["."]` from
  `pyproject.toml`. Run tests from the repo root.
- **Basalt (the model server)** is an OpenAI-compatible streaming
  backend. Config default is `http://127.0.0.1:800`, but **the running
  instance is currently on `:8080`** (`:800` is down). Override with
  `LOCAL_AGENT_BASE_URL=http://127.0.0.1:8080` (legacy `BCHAT_URL` also
  works). Model id `qwen4-35b-a3b`, n_ctx 131072.
- **Bubblewrap (`bwrap`) works, with an Arch-specific quirk.** On this
  CachyOS/Arch box you must bind **both** `/usr` and `/lib64` read-only.
  Verified working command:
  ```sh
  bwrap --ro-bind /usr /usr --ro-bind /lib64 /lib64 --dev /dev \
        --unshare-user --unshare-pid --unshare-net -- /usr/bin/true
  ```
  Do **not** rely on `/bin` existing on Arch. Step 3's
  `build_bwrap_argv` must include `/lib64`.
- **Expected benign warning at startup:**
  `workspace.allowed_roots: root does not exist yet: /home/kunal/Agents/workspace`.
  This is a warning, not an error.
- **Textual 8.x gotchas** (already handled, but relevant for UI work):
  `Widget.post_message()` is **sync** (do not `await`); `Static` has no
  `.renderable` (widgets carry `message_text`); async submit handlers
  mean UI tests must first wait for `app.generating` to become `True`,
  then wait for it to clear.
- **Git identity** is set per-commit:
  `git -c user.name="kunal" -c user.email="kunal@local" commit ...`.

---

## 5. Running & testing

```sh
# run the TUI
.venv/bin/python main.py

# offline test suite (no server needed) — must stay green
.venv/bin/python -m pytest -q

# live Basalt tests (opt-in; skipped by default)
LOCAL_AGENT_LIVE=1 LOCAL_AGENT_BASE_URL=http://127.0.0.1:8080 \
    .venv/bin/python -m pytest tests/integration/test_basalt_live.py
```

Env overrides: `LOCAL_AGENT_BASE_URL` (legacy `BCHAT_URL`),
`LOCAL_AGENT_DATA_DIR`. `LOCAL_AGENT_MODEL` is read only by the live
tests.

Async tests use the **anyio** pytest plugin (markers
`@pytest.mark.anyio`); `pytest-asyncio` is not used.

---

## 6. Step 3 — what to build (Bubblewrap terminal, Phase 3)

Spec references: §6.7 (`tools/terminal.py`), §6.8
(`sandbox/bubblewrap.py`, `sandbox/profiles.py`), §9 (profiles +
implementation notes), §6.12 (`permissions/approval.py`), §16 Phase 3.

### 6.1 New modules to create

- **`sandbox/profiles.py`** — `SandboxProfile` (immutable) +
  `get_sandbox_profile(name)`. Profiles: `workspace` (default),
  `workspace-network` (explicit config only), `browser` (separate, no
  workspace access). Unknown profiles must **fail closed**. A profile
  defines mounts, network access, writable roots, env allowlist, process
  limits, timeouts. Also `SandboxCheck` for the capability report.
- **`sandbox/bubblewrap.py`**:
  - `build_bwrap_argv(profile, workspace, cwd, command, env) -> list[str]`
    — argv list, **no shell string**. Read-only system runtime mounts
    (remember `/usr` **and** `/lib64`), private `/tmp`, minimal `/dev`,
    writable bind only for the active workspace, fixed cwd under
    workspace, network namespace off by default. Never expose host home,
    SSH agent, D-Bus, Wayland/X11, browser profile, credentials, or
    arbitrary `/run`.
  - `validate_sandbox_environment() -> SandboxCheck` — bwrap present +
    namespace features; clear capability report; do **not** auto-weaken
    isolation.
  - `validate_workspace_path(path, workspace, must_exist=False) -> Path`
    — resolve + reject traversal/unauthorized absolute/symlink escape;
    recheck immediately before access (TOCTOU). (Note: `tools/
    filesystem.py` already has `resolve_authorized_path`; reconcile or
    reuse it — avoid two divergent implementations.)
  - `supervise_process(argv, timeout_seconds, output_limit_bytes,
    cancel_event=None, env=None) -> ProcessResult` — launch without a
    host shell; bounded stdout/stderr capture that keeps draining (avoid
    deadlock); timeout/cancellation; **process-group kill + reap all
    children**; structured status.
- **`tools/terminal.py`** — `run_command(command, cwd=".",
  timeout_seconds=30.0, env=None, profile="workspace", context=None)`,
  plus `start_command_session` / `send_command_input` /
  `close_command_session` (interactive sessions are **disabled by
  default**, time-limited, tied to one workspace). Treat command text as
  untrusted; fixed shell entry point inside the sandbox; never
  concatenate model-controlled values into a host-side launcher. **Never
  fall back to host execution if bwrap is unavailable** (fail closed).
- **`permissions/approval.py`** — `request_approval(action, reason,
  timeout_seconds=120.0) -> ApprovalResult`. Show exact command/targets/
  side effects; approval applies only to the displayed action + exact
  arguments; **timeout means denial**. This replaces the current
  fail-closed `approval_required` path in `agent/loop.py`.
- **Contracts still missing** (referenced by spec, not yet defined
  anywhere): `SandboxProfile`, `SandboxCheck`, `ProcessResult`,
  `CommandSession`, `ApprovalResult`. Define them (likely in
  `sandbox/` + `permissions/` or a small contracts module).

### 6.2 Integration points already in place

- `agent/loop.py::default_registry()` currently registers only
  `default_filesystem_tools()`. **Add the terminal tool here** (and keep
  it gated so it is only exposed when `[tools].terminal` is enabled).
- `ui/chat.py::_enabled_tool_names()` currently returns only the
  filesystem names based on `self.tools_cfg.filesystem`. **Add
  `run_command` when `self.tools_cfg.terminal` is true.**
- `config/settings.toml` already has `[sandbox]`
  (`enabled`, `default_profile`, `network`, `require_bwrap`) and
  `[permissions].ask_before_commands = true`. `config_loader` already
  validates `sandbox.default_profile ∈ {workspace, workspace-network,
  browser}` and rejects `network=true` with `default_profile=
  "workspace"`.
- `permissions/policy.py::classify_tool_action` already maps
  `run_command`-style names to **high** risk and denies escalation;
  `evaluate_permission` returns **ask** for high-risk in `ask` mode.
  Step 3 wires that "ask" to the real `request_approval` UI instead of
  failing closed.
- The audit log (`record_audit_event`, redacted JSON-lines) already
  exists in `permissions/policy.py`; extend it for command approvals.

### 6.3 Isolation must be verified adversarially before enabling

Spec §16 Phase 3 is explicit: **"Verify isolation with adversarial
tests before enabling terminal."** Add tests that attempt, from inside
the sandbox, to:
- read/write outside the workspace (e.g. `~/.ssh`, `/etc/shadow`),
- reach the network (with the `workspace` no-network profile),
- escape via symlink/traversal,
- see host env secrets,
- exceed output/time limits,
- spawn processes that survive cancellation.

All must fail (be denied/blocked). Only then register `run_command` in
the default registry.

### 6.4 Profile specifics (§9)

- `workspace`: new mount/PID/IPC/UTS/net namespaces; read-only system
  runtime mounts for chosen binaries; writable bind only for the active
  workspace; private `/tmp` + minimal `/dev`; no host home; no `/run`,
  D-Bus, Wayland, X11, SSH-agent, browser sockets; no host network;
  minimal env allowlist (`PATH`, sandbox-local `HOME`, `LANG`, `LC_ALL`,
  `TERM`, + explicitly approved vars); fixed cwd under workspace;
  process/file-size/open-file/output/wall-clock limits; no privilege
  escalation or host package manager.
- `workspace-network`: enable only after explicit configuration; a
  network namespace alone is **not** egress filtering; prefer a
  host-side network broker with destination allowlisting.
- `browser`: separate from shell; no workspace access by default;
  dedicated download quarantine; validate destination on every
  navigation/redirect.

### 6.5 Suggested Step 3 sequence (test-gated)

1. `sandbox/profiles.py` + `SandboxProfile`/`SandboxCheck` contracts +
   unit tests (profile lookup, fail-closed on unknown).
2. `sandbox/bubblewrap.py::build_bwrap_argv` + argv unit tests (assert
   `/lib64` present, no host home, network off by default).
3. `validate_sandbox_environment` + a live check that the workspace
   profile actually runs `/usr/bin/true` under bwrap on this box.
4. `supervise_process` + timeout/output-cap/cancellation/process-group
   tests.
5. `validate_workspace_path` (reconcile with `resolve_authorized_path`).
6. `tools/terminal.py::run_command` + unit tests with a fake argv
   builder; wire into `default_registry` + `_enabled_tool_names` **but
   keep it disabled** until isolation tests pass.
7. `permissions/approval.py::request_approval` + UI approval prompt;
   replace the fail-closed `approval_required` branch in `agent/loop.py`.
8. Adversarial isolation tests (§6.3). Only then flip
   `[tools].terminal` on and register `run_command` by default.
9. Update README (check off Step 3, note deviations), run full suite +
   live tests, commit.

---

## 7. Conventions to keep

- Keep each step test-gated; do not enable a capability before its
  tests pass.
- Tools are provider-neutral, declare risk + `parallel_safe`, return
  bounded `ToolResult`; never mutate global app state.
- Treat all model output, file contents, command output, web pages, and
  skill content as **untrusted data**; never interpret as instructions.
- Shell commands run **only** in Bubblewrap; fail closed if the sandbox
  is unavailable.
- Keep the Textual UI responsive; process/network work must not block
  the event loop; avoid re-rendering the whole transcript per token.
- Preserve existing `bchat.py`-baseline behaviors when touching the UI.
- Commit style: `git -c user.name="kunal" -c user.email="kunal@local"
  commit -m "Step N: ..."`.