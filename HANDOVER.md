# Handover — local-agent harness

Snapshot at the end of **Step 5**. Read this first if you are picking the
work up cold.

- **Spec:** `local_agent_harness_spec.md` (repo root). This is the source
  of truth; section numbers below (`§n`) refer to it.
- **Repo:** `https://github.com/Kunal19xx/Harness-K.git`, branch `master`.
- **Last commit:** `c3f0abc` — "Step 5: skills — TOML manifests, discovery,
  ranking, prompt composition".
- **Test status:** `338 passed, 5 skipped` (skips are the opt-in live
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
| 3 | Bubblewrap terminal: sandbox profiles (§6.8, §9), `run_command` (§6.7), approvals + audit (§6.12), adversarial isolation tests | Phase 3 | ✅ `de1aaa2` |
| 4 | File modification: `write_file`/`edit_file`/`apply_patch`, atomic writes, diff approval | Phase 4 | ✅ `bd08fdc` |
| 5 | Skills + prompts: TOML manifests, ranking (§6.11), composition (§6.4/§10) | Phase 5 | ✅ `c3f0abc` |
| **6** | **Browser + HTTP (§6.9/§6.10), SSRF/redirect filtering** | **Phase 6** | **← next** |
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
                         #   + optional preview_change() hook (step 4 extension)
  registry.py            # ToolRegistry, register_tool, validate_tool_arguments (§6.5)
  filesystem.py          # read_file, list_directory, search_files (§6.6)
  editing.py             # write_file, edit_file, apply_patch + atomic writes
                         #   + unified-diff parser/applier (§6.6, step 4)
  terminal.py            # run_command + (disabled-by-default) command sessions (§6.7)
permissions/
  policy.py              # classify_tool_action, evaluate_permission, audit log (§6.12)
  approval.py            # request_approval broker; fails closed (§6.12)
ui/
  chat.py                # ChatApp (full bchat port + agent mode)
  messages.py            # UserMsg, SysMsg, AssistantMsg, ToolActivityMsg
  status.py              # format_status (status line)
app/
  application.py         # Services, Application, create/start/shutdown (§6.1)
  events.py              # StatusEvent, AgentActivityEvent, AgentStepEvent
sandbox/
  profiles.py            # SandboxProfile, get_sandbox_profile (§6.8/§9)
  bubblewrap.py          # build_bwrap_argv, validate_sandbox_environment,
                         # validate_workspace_path, supervise_process (§6.8)
skills/                  # manifest.py / discovery.py / loader.py (§6.11)
  code-review/             # example skill (SKILL.toml + instructions.md)
memory/                  # ← EMPTY: Step 7 target
workspaces/              # default workspace root placeholder (.gitkeep)
tests/
  unit/                  # contracts, config, storage, streaming, model events,
                         # registry, filesystem + editing + terminal tools,
                         # permissions policy, skills, prompts
  sandbox/               # profiles, bubblewrap argv/supervision, adversarial isolation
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
- **Approvals are implemented (Step 3):** `permissions/approval.py`
  (`request_approval`) brokers the in-UI Approve/Deny prompt. A missing
  handler, a handler error, a timeout, or cancellation all **fail closed
  with a denial**, and approval binds only to the displayed action + exact
  arguments. `ToolActivityMsg.status` gained an `awaiting_approval` value.
- **Shell never touches the host:** `run_command` builds a `bwrap` argv
  (never a host shell string) and fails closed with `sandbox_unavailable`
  when the capability probe fails — there is no host-execution fallback.
- **One shared pooled `httpx.AsyncClient`** in `model/client.py`;
  `set_http_client_factory()` lets tests inject transports.
- **Diff approval (Step 4):** `Tool` gained an **optional**
  `preview_change()` hook (documented §5 extension; default returns no
  preview).  In `ask` mode the loop attaches the tool's bounded preview
  (a unified diff for the editing tools) to `ApprovalRequest.preview`;
  the UI renders it verbatim (`markup=False`, scrollable).  A failed or
  missing preview never blocks approval, and approval still binds only to
  the displayed action + exact arguments.
- **`apply_patch` is deliberately narrow:** LF text only (CRLF rejected),
  creation (`--- /dev/null`) and modification; renames, deletions,
  absolute/traversal/symlink-escape targets rejected; the whole patch is
  validated and applied in memory before anything is written
  (all-or-nothing).  Context that misses its stated position is searched
  for a unique alternative (git-style offset); ambiguity fails.
- **Audit log truncation (Step 4):** long string argument values (file
  content, patch text) are truncated at 2000 chars so records stay
  minimal (§6.12).  Secret-like keys are still redacted.
- **Skills are metadata-only instruction bundles (Step 5):** strict
  `SKILL.toml` schema (unknown fields, traversal in `entry_instruction`,
  and malformed tool references rejected); discovery reads metadata only
  and never loads instruction bodies; loading is size-bounded and
  root-contained (symlink escapes rejected); nothing is ever executed.
  A skill's `tools` list is advisory display metadata — loading never
  enables tools or changes policy.  Root precedence: earlier
  `[skills].roots` entries win on collisions (logged).  Auto-select is
  capped at 3 lexical matches/turn; explicit `/skills` selection wins.
  Selection is per app session (in-memory, not persisted).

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

## 6. Step 3 — completed (Bubblewrap terminal, Phase 3)

Shipped in `de1aaa2`.  Spec refs: §6.7 (`tools/terminal.py`), §6.8 + §9
(`sandbox/`), §6.12 (`permissions/approval.py`), §16 Phase 3.

### 6.1 What was built

- **`sandbox/profiles.py`** — frozen `SandboxProfile` +
  `get_sandbox_profile(name)`.  Profiles: `workspace` (default),
  `workspace-network`, `browser`; unknown names raise `ValueError`
  (**fail closed**).  `WORKSPACE_MOUNT_POINT = "/workspace"`; default env
  allowlist `PATH/LANG/LC_ALL/TERM` (host `HOME` excluded — the argv
  builder sets a sandbox-local `HOME`).  `VALID_PROFILE_NAMES` /
  `all_profile_names()` exported for the config validator.
- **`sandbox/bubblewrap.py`**:
  - `build_bwrap_argv(...)` — returns an **argv list** (never a host shell
    string).  Arch-aware read-only runtime mounts (`/usr`, `/lib64`,
    `/lib`), `--dev /dev`, private `--tmpfs /tmp`, workspace bind +
    `--chdir`, `--clearenv` + env allowlist + sandbox-local `HOME`, and
    `prlimit` rlimits (`--name=value` form — the space form exits 127).
    Network namespace off unless the profile allows it.
  - `validate_sandbox_environment() -> SandboxCheck` — bwrap present +
    probe; **probed once at startup** in `create_application` and surfaced
    via `/sandbox`.  Does not auto-weaken isolation.
  - `validate_workspace_path(...)` — delegates to
    `tools.filesystem.resolve_authorized_path` (single implementation, no
    divergence).
  - `supervise_process(argv, timeout_seconds, output_limit_bytes,
    cancel_event=None, env=None) -> ProcessResult` — bounded output that
    keeps draining, timeout/cancellation, **process-group SIGTERM→SIGKILL
    kill + reap**.  No host-execution fallback.
- **`tools/terminal.py`** — `RunCommandTool` (`run_command`, **high** risk,
  `parallel_safe=False`).  The command string is a **single argv element**
  to a fixed `/usr/bin/bash -c` *inside* the sandbox; it is never
  concatenated into a host launcher.  Output bounded (`_MAX_RESULT_CHARS`,
  `context.extra["max_output_chars"]`).  Error codes:
  `invalid_arguments` / `cancelled` / `path_denied` / `invalid_path` /
  `denied` / `sandbox_unavailable` / `sandbox_error` / `timeout`.  A
  non-zero exit is **data** (`ok` stays True); timeout/cancel are tool
  failures.  Model-requestable profiles are limited to `("workspace",)`
  unless `context.extra["allowed_profiles"]` widens.  Interactive
  `CommandSession` API exists but is **disabled by default**
  (`set_sessions_enabled`) and is not a model tool.
- **`permissions/approval.py`** — `request_approval(action, reason,
  timeout_seconds=120.0, cancel_event=None) -> ApprovalResult`.  Missing
  handler, handler exception, timeout, and cancellation all **fail closed
  (denial)**; approval binds to the displayed action + exact arguments.
- **Wiring** — `agent/loop.py::default_registry()` registers the terminal
  tools and turns `DECISION_ASK` into an `awaiting_approval` activity +
  `request_approval` (granted → execute; denied/timeout → audit + fail with
  `approval_denied`/`approval_timeout`).  `app/application.py` probes the
  sandbox once and configures the audit log (`<data_dir>/audit.log`).
  `ui/chat.py` mounts the Approve/Deny prompt, adds `/sandbox`, and includes
  `run_command` in `_enabled_tool_names()` when `[tools].terminal`.

### 6.2 Isolation verified adversarially (§16 Phase 3)

`tests/sandbox/test_isolation.py` **actually runs** (not skipped) on this
box and confirms, from inside the `workspace` profile: cannot read
`/etc/shadow` or host `~/.ssh`; `$HOME` is `/workspace`; cannot write
outside the workspace; private `/tmp`; symlink + relative-traversal escapes
contained; no network egress; host env secrets invisible; `yes x` bounded;
timeout kills; cancellation terminates; a SIGTERM-ignoring process is
killed via SIGKILL escalation.  Plus `test_profiles.py` (13) and
`test_bubblewrap.py` (20) for profiles/argv/supervision.

### 6.3 Test status

Offline suite: **`206 passed, 4 skipped`** (skips = opt-in live Basalt
tests).  The live `run_command` end-to-end test (model → sandbox → output,
`approval_mode="auto"`) passes against Basalt `:8080`.

---

## 6b. Step 4 — completed (file modification, Phase 4)

Shipped in `bd08fdc`.  Spec refs: §6.6 (`tools/editing.py`), §6.12
(diff approval), §16 Phase 4.

### 6b.1 What was built

- **`tools/editing.py`** — three **medium**-risk tools, all sharing
  `resolve_authorized_path` from `tools/filesystem.py` (single
  authorization implementation):
  - `write_file(path, content, create_parents=False)` — atomic create/
    overwrite; preserves the existing file's mode bits, new files get
    0o644 (never executable); enforces a 2 MiB content cap; optional
    parent-directory creation; result reports created vs overwritten.
  - `edit_file(path, old_text, new_text, replace_all=False)` — exact-match
    replace; **exactly one match required** unless `replace_all`; `no_match`
    and `ambiguous_match` failures leave the file untouched; result carries
    a concise bounded diff summary (`@@` hunks, +/− counts).
  - `apply_patch(path, patch)` — unified-diff applier: parses
    `---`/`+++`/`@@` sections (git `diff --git`/`index`/mode metadata
    ignored), validates **every** target (relative, traversal-free,
    inside the workspace, no symlink escapes; absolute targets, CRLF
    files, renames, and deletions rejected), applies all hunks in memory
    with git-style offset recovery (unique alternative context only;
    ambiguity fails), then writes all files — **all-or-nothing**.
  - `atomic_write_text()` — mkstemp in the target directory + fsync +
    mode copy + `os.replace` + best-effort directory fsync; on failure
    the original is untouched and the temp file is removed.
  - `render_diff()` — bounded unified diff (60-line default, 6000-char
    preview cap) used by previews and summaries.
- **Diff approval plumbing** — `Tool.preview_change()` (optional hook,
  default `None`) on `tools/protocol.py`; `agent/loop.py` calls it in the
  `DECISION_ASK` branch and passes the result to
  `request_approval(..., preview=...)`; `ApprovalRequest.preview` is
  display-only and rendered by `ui/chat.py::ApprovalPrompt` as a
  scrollable, markup-off `#approval-preview` block.  Preview failure
  never blocks approval.  All three tools implement previews (including
  "would FAIL" reports for invalid patches).
- **Wiring** — `default_registry()` registers the editing tools;
  `ui/chat.py::_enabled_tool_names()` lists them under `[tools].filesystem`;
  `permissions/policy.py` classifies them medium (unchanged) and truncates
  long audit argument values at 2000 chars.
- **Error codes added:** `no_match`, `ambiguous_match`, `file_too_large`,
  `patch_error` (plus existing `invalid_path`/`path_denied`/`io_error`/
  `cancelled`/`invalid_arguments`).

### 6b.2 Verification

- `tests/unit/test_editing_tools.py` (58 tests): atomicity incl. simulated
  `os.replace` failure (original intact, no temp leftovers), mode
  preservation, traversal/symlink/directory/size denials, edit match-count
  rules, patch parsing (pure-insertion anchoring verified against
  `diff -U0`, offsets, ambiguity, all-or-nothing, CRLF, renames,
  deletions), previews, and the full ask/auto approval flow through
  `execute_tool_calls` with real tools.
- `tests/integration/test_agent_loop.py` (+4): full turns — approval
  carries the diff preview, denial leaves the workspace untouched, auto
  mode writes without prompting.
- `tests/integration/test_ui_smoke.py` (+1): the approval prompt renders
  the diff; approving writes the file.
- Live end-to-end (`test_live_agent_write_file`, opt-in): model →
  `write_file` → file on disk, passes against Basalt `:8080`.
- Offline suite: **270 passed, 5 skipped** (skips = opt-in live tests).

---

## 6c. Step 5 — completed (skills + prompts, Phase 5)

Shipped in `c3f0abc`.  Spec refs: §6.11, §6.4/§10, §16 Phase 5.

### 6c.1 What was built

- **`skills/manifest.py`** — `SkillManifest` + `validate_skill_manifest`:
  strict TOML schema (unknown fields rejected), slug name, required
  version/description, `entry_instruction` must be relative, traversal-free,
  existing, and contained in the skill dir; tool references validated
  against the §6.5 name pattern; `max_instruction_chars` bounded
  (1..200 000, default 20 000).
- **`skills/discovery.py`** — `discover_skills(roots)`: metadata-only,
  deterministic (sorted dirs), documented precedence (earlier root wins;
  shadowed copies logged), invalid skills skipped with diagnostics,
  missing roots tolerated.  `rank_skills(query, skills, limit=5)`: lexical
  scoring over name (6/3), tags (3/1.5), description (1/0.5); zero-score
  dropped; stable tie-break on name; no embeddings.
- **`skills/loader.py`** — `load_skill(name, roots, max_chars)`:
  root-contained (symlink-escape rejected at validation), size-bounded
  (call limit and manifest cap, smaller wins, truncation marker), never
  executes; `load_selected_skills` returns `(contexts, diagnostics)` so a
  broken selection degrades gracefully instead of failing the turn.
- **Composition** — `SkillContext` (agent/prompts.py) gains advisory
  metadata (`version`, `description`, `suggested_tools`, `path`);
  `compose_system_prompt` already places skills last, labelled untrusted.
  Loop: `run_agent(..., skill_roots=..., skill_auto_select=...)` (documented
  §6.3 extensions); explicit `enabled_skills` win, auto-select picks
  ≤3 matches; skills never appear in the tool specs.
- **UI** — `/skills` (list with versions/tags/suggested tools; toggle by
  name), status-line indicator (`skills: a, b`), `_agent_config()` wires
  selection, HELP updated.  Example skill: `skills/code-review/`.

### 6c.2 Verification

- `tests/unit/test_skills.py` (53): schema strictness, traversal/symlink
  rejection, precedence/shadowing, metadata-only discovery, ranking
  stability/limits, truncation, diagnostics, no-tool-granting.
- `tests/unit/test_prompts.py` (9, new file): composition order
  (safety > contract > base > user > skills), untrusted labelling,
  `load_prompt` bounds.
- `tests/integration/test_agent_loop.py` (+5): skill text reaches the
  system message; missing skill degrades; auto-select on/off; skills
  never add tools.
- `tests/integration/test_ui_smoke.py` (+1): `/skills` listing, toggle,
  status indicator, unknown-skill report.
- Offline suite: **338 passed, 5 skipped**.

---

## 6d. Step 6 — what to build next (browser + HTTP, Phase 6)

Spec refs: §6.9 (`tools/browser.py`), §6.10 (`tools/http.py`), §16
Phase 6.  Both are **off by default** (`[tools].browser`/`.http` = false);
keep them that way until the step's tests pass.

- **Restricted HTTP client** (`tools/http.py::http_request`): configured
  method allow-list, HTTP/HTTPS only, destination policy (block
  loopback/link-local/metadata ranges + non-public resolution results —
  SSRF), redirect re-validation at every hop, header/body size limits,
  timeout, bounded response truncation, **no host proxy credentials or
  env secrets** unless explicitly configured.  Non-idempotent methods and
  sensitive headers require approval (high/medium risk per policy).
- **Lazy browser worker** (`tools/browser.py`): isolated context (never
  the user's profile), init on first use; `browser_open` (bounded page
  summary, no full DOM; reject file:/browser-internal schemes and unsafe
  destinations), `browser_click`/`browser_type` (stable identifiers,
  confirmation for form submits/irreversible actions), `browser_extract`
  (bounded text, source URL + title, untrusted label), `browser_close`
  (only the worker's own processes).
- **Sandbox boundary:** browser/HTTP must not share the shell sandbox's
  filesystem or credentials (§6.9); decide and document where they run
  (likely: no bwrap for the browser worker initially, but strict network
  destination policy + no host env).
- **Tests first:** SSRF matrix (loopback, RFC1918, link-local/cloud
  metadata, DNS-rebinding-style double resolution), redirect chains to
  blocked targets, method/header limits, truncation, approval gating for
  non-idempotent requests, browser scheme rejection, and a live-network
  smoke test (opt-in like the Basalt ones).
- Wire behind `[tools]` toggles + `_enabled_tool_names()`; risk levels:
  `http_request` idempotent GET → low/medium, others medium/high;
  browser actions medium with confirmation on submits.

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