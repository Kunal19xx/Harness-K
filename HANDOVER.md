# Handover — local-agent harness

Snapshot after the **code-review backlog** (`CODE_REVIEW_local-agent.md`;
suggested-order steps 1–7 + every no-design-discussion fix, plus the
untrusted-content design items #23/#24), the **post-backlog batches**
(port correction `8b8a58f`, sandbox + installer `6315069`, defaults
`3cfe719`), and the **`/tools` mode-awareness fix** (`69c4ecb`) +
all-in-one regen (`e3ef51b`).  All §16 phases are built; read this first
if you are picking the work up cold.

- **Spec:** `local_agent_harness_spec.md` (repo root). This is the source
  of truth; section numbers below (`§n`) refer to it.
- **Repo:** `https://github.com/Kunal19xx/Harness-K.git`, branch `master`.
- **Latest code commits:** `69c4ecb` (/tools fix) + `e3ef51b` (all-in-one
  regen); this doc update lands right after them.
- **Test status:** offline `813 passed, 10 skipped`; against a running
  Basalt server `8 passed, 2 skipped` (the 2 skips need outbound DNS,
  which this sandbox lacks; see "Running tests" below).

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
| 6 | Browser + HTTP (§6.9/§6.10), SSRF/redirect filtering | Phase 6 | ✅ `ab1d447` |
| 7 | Memory + FTS (§6.14), context compaction, UI polish, profiling | Phase 7 | ✅ `812869f` |
| — | Acceptance pass: live verification, disconnect tests, §17/§18 audit | — | ✅ `be32a51` |

All §16 phases are built and their step tests pass.  What remains is
optional polish (see §6f/§6g).

---

## 2. Repo layout (current)

Everything lives directly at the repo root (no `local-agent/` subdir).

```
main.py                  # TUI entry point
errors.py                # shared typed-error hierarchy (§13)
pyproject.toml           # pytest config (pythonpath=["."]), deps
README.md                # user-facing setup + configuration guide
local_agent_all_in_one.py  # generated single-file review copy (§6h.2)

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
                         #   + max_memory_context_tokens (step 7)
  loop.py                # run_agent, execute_tool_calls, should_continue, cancel_agent_run (§6.3/§8)
  prompts.py             # compose_system_prompt, load_prompt (§6.4/§10) + NoteContext (step 7)
  context.py             # build_model_messages, compact_history, estimate_message_tokens (§8, step 7)
tools/
  protocol.py            # ToolSpec, ToolCall, ToolResult, ToolContext, Tool base (§5)
                         #   + optional preview_change() hook (step 4 extension)
  registry.py            # ToolRegistry, register_tool, validate_tool_arguments (§6.5)
  filesystem.py          # read_file, list_directory, search_files (§6.6)
  editing.py             # write_file, edit_file, apply_patch + atomic writes
                         #   + unified-diff parser/applier (§6.6, step 4)
  terminal.py            # run_command + (disabled-by-default) command sessions (§6.7)
  netpolicy.py           # shared network destination policy / SSRF guard (§6.9/§6.10, step 6)
  http.py                # http_request: streaming, RAM-bounded client (§6.10, step 6)
  browser.py             # lazy isolated browser worker + browser_* tools (§6.9, step 6)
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
scripts/                 # install.sh (Harness-K installer → harness-k launcher)
skills/                  # manifest.py / discovery.py / loader.py (§6.11)
  bash-usage/, code-review/, python-venv/   # starter skills
memory/                  # manager.py (MemoryStore, MemoryNote) + retrieval.py (§6.14, step 7)
workspaces/              # default workspace root placeholder (.gitkeep)
tests/
  unit/                  # contracts, config, storage, streaming, model events,
                         # registry, filesystem + editing + terminal tools,
                         # permissions policy, skills, prompts, netpolicy +
                         # http + browser tools, memory + compaction (step 7)
  sandbox/               # profiles, bubblewrap argv/supervision, adversarial isolation
  integration/           # model client, UI smoke, agent loop, performance smoke,
                         # Basalt live + live network (opt-in)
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
- **Network tools are RAM-first and fail closed (Step 6):** `http_request`
  streams responses in 16 KiB chunks and stops at a hard 256 KiB byte cap
  (the body is never fully buffered; one extra chunk proves truncation);
  redirects are manual and bounded, re-validating the destination on every
  hop; only GET/HEAD/POST; sensitive request headers rejected; body/timeout
  caps.  The browser worker launches lazily on first use in a turn, uses a
  fresh headless context (never the user's profile), and fails closed with
  `browser_unavailable` when Playwright is absent — no host fallback.
  A shared bounded-pool `httpx.AsyncClient` (key `http_client`) and the
  worker (key `browser_worker`) live on the per-turn `ToolContext` and are
  released by `run_agent`'s `finally` (`_release_turn_resources`) — no
  pools or browser processes survive a turn.
- **SSRF policy (§6.9/§6.10, §17 rule 12):** http/https only, no userinfo,
  public unicast destinations only (loopback/private/link-local incl. the
  cloud-metadata range/CGNAT/multicast/reserved blocked; every resolved
  record must be public — no mixed A/AAAA bypass).  `_check_ip` blocks by
  explicit category rather than `is_global` alone because Python 3.14
  reports multicast as global.  DNS runs via `asyncio.to_thread`.  DNS
  rebinding at connect time is documented residual risk (per-hop
  revalidation shrinks the window; pinning is future work).
- **`run_agent` gains `tools_config`** (documented §6.3 extension): the
  `[tools]` group toggles gate registration in `default_registry`
  (http/browser off by default) and the UI's `_enabled_tool_names()`.
  All browser tools are classified **high** by the name-based policy rule
  (stricter than the §7 catalog's per-tool gradings, which are
  approximations anyway); `http_request` is medium → approval in `ask`
  mode for *any* method (spec §6.10 asks only for non-idempotent ones —
  documented stricter deviation).
- **No download path exists (Step 6):** nothing in the HTTP or browser
  tools writes files to disk, so the spec's "download quarantine" has no
  surface to act on in v1; revisit if downloads are ever added.
- **Memory notes are app-level and user-managed (Step 7):** notes are
  created/edited/deleted only through `/notes` (the model never gets a
  note-writing tool and never builds an inferred profile), stored in the
  app SQLite db (migration 2: `notes` table), and retrieved per agent
  turn only when `[tools].memory` is on.  Retrieved snippets are bounded
  by `AgentConfig.max_memory_context_tokens` (default 1000, §6.14) and
  composed into the system prompt as labelled-untrusted user content —
  never policy.  §6.14 free functions became `MemoryStore` methods +
  `memory/retrieval.py` helpers (same no-global-state rationale as
  `SessionStore`).
- **FTS5 external-content tables + lexical fallback (Step 7):** search
  uses FTS5 (`content='notes'`, rowid sync triggers) when the SQLite
  build supports it, else a bounded `LIKE` scan; FTS terms are quoted
  (no syntax injection) and OR-joined with bm25 ranking; empty query
  retrieves nothing.  Standalone (non-external) FTS5 tables were tried
  first and rejected: their `'delete'` trigger command fails with
  "SQL logic error" — external content is the documented pattern that
  works.
- **Compaction is a model-request projection only (Step 7):**
  `compact_history` drops from the front in whole groups (assistant
  tool-call messages are never separated from their tool results), keeps
  a trailing 8-message window, and records an omission marker; the
  canonical session in the store is never truncated.  Opt-in via
  `AgentConfig.max_context_tokens` (default `None` = off) so chat-mode
  baseline behaviour is untouched.

---

## 4. Environment notes (important)

- **Python 3.14.10.** Venv at `.venv` created with
  `uv venv .venv --system-site-packages` (reuses system textual/rich/
  httpx/pytest/anyio). **No network/PyPI access** (DNS fails) — do not
  try to `pip install`; everything needed is already on the system.
  Consequence for tests: unit tests that would normally resolve a
  hostname must use literal public IPs (e.g. `https://93.184.216.34/`)
  or monkeypatch the resolver — the `no_dns` autouse fixtures in
  `tests/unit/test_http_tool.py` / `test_browser_tools.py` show the
  pattern; full DNS behaviour is tested with faked `getaddrinfo` in
  `tests/unit/test_netpolicy.py`.
- **Playwright is NOT installed** and no chromium/chrome binary exists on
  this box.  The browser tools therefore fail closed (`browser_unavailable`)
  in every environment check; the `PlaywrightWorker` adapter in
  `tools/browser.py` is best-effort and only exercised if the engine is
  installed later.  `httpx` 0.29.0 is available (system site-packages) and
  is what the HTTP tool and model client use.
- **No editable install.** pytest uses `pythonpath=["."]` from
  `pyproject.toml`. Run tests from the repo root.
- **Basalt (the model server)** is an OpenAI-compatible streaming
  backend. Default `base_url` is `http://127.0.0.1:8080` (moved from
  `:800` in `8b8a58f`); override with `LOCAL_AGENT_BASE_URL` (legacy
  `BCHAT_URL` also works). Model id `qwen4-35b-a3b`, n_ctx 262144.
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

# live network smoke for http_request (opt-in; needs public outbound HTTPS)
LOCAL_AGENT_LIVE=1 .venv/bin/python -m pytest tests/integration/test_live_network.py

# live performance measurement (opt-in; needs a running Basalt server)
LOCAL_AGENT_LIVE=1 LOCAL_AGENT_BASE_URL=http://127.0.0.1:8080 \
    .venv/bin/python -m pytest tests/integration/test_live_performance.py -q -s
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

## 6d. Step 6 — completed (browser + HTTP, Phase 6)

Shipped in `ab1d447`.  Spec refs: §6.9, §6.10, §16 Phase 6.

### 6d.1 What was built

- **`tools/netpolicy.py`** — shared destination policy: http/https only,
  no userinfo, public unicast only (explicit category checks — not
  `is_global` alone, because Python 3.14 reports multicast as global);
  hostnames must resolve to **all-public** records (no mixed A/AAAA
  bypass); `getaddrinfo` via `asyncio.to_thread`; DNS failure fails
  closed.  DNS-rebinding-at-connect-time documented as residual risk.
- **`tools/http.py`** — `http_request` (medium): GET/HEAD/POST only;
  streaming bounded read (16 KiB chunks, 256 KiB cap, one extra chunk
  proves truncation, cancellation honored between chunks); manual
  bounded redirects with per-hop re-validation; sensitive request headers
  rejected; body/header/timeout caps; binary responses summarized not
  decoded; shared per-turn `httpx.AsyncClient` (bounded pool) cached on
  `ToolContext.extra["http_client"]`; error codes `blocked_destination`,
  `invalid_arguments`, `io_error`, `http_error`.
- **`tools/browser.py`** — lazy isolated worker (`browser_open`/`click`/
  `type`/`extract`/`close`, all high): `engine_available()` probes
  Playwright via `find_spec` (no side effects); without an engine every
  action fails closed with `browser_unavailable` (run_command precedent);
  `PlaywrightWorker` adapter (one headless Chromium/context/page, lazy
  import, best-effort teardown); worker cached on
  `ToolContext.extra["browser_worker"]`; extraction bounded + labelled
  untrusted with source URL; close releases only this run's worker.
- **Wiring** — `default_registry(tools_config)` gates http/browser
  registration (stock `ToolsConfig()` = off); `run_agent`/`_run_turn`
  gain `tools_config` (documented §6.3 extension) plus a `turn_resources`
  holder; `_release_turn_resources` closes the client and worker in
  `run_agent`'s `finally` (nothing survives a turn — RAM discipline).
  UI: `_enabled_tool_names()` lists network tools per `[tools]` gate;
  `tools_config=config.tools` passed to `run_agent`.  Policy: medium-risk
  approval message made tool-neutral (HTTP is not a workspace write).

### 6d.2 Verification

- `tests/unit/test_netpolicy.py` (41): scheme/userinfo/port rejection,
  literal-IP block matrix (loopback/RFC1918/link-local/metadata/CGNAT/
  multicast/reserved/IPv6), mixed-record rejection, DNS failure, and a
  threaded-resolution test proving the event loop stays responsive.
- `tests/unit/test_http_tool.py` (40, offline via `httpx.MockTransport`):
  method allow-list, body rules, sensitive-header rejection, SSRF
  (client never created for blocked targets), redirect following /
  blocked-hop / loop-limit, stream + char truncation, binary summary,
  HEAD/204/304 handling, timeout surfacing, per-turn client reuse,
  cancellation.
- `tests/unit/test_browser_tools.py` (20): fail-closed without engine,
  URL/scheme blocking before worker start, wait_until validation, worker
  reuse, error mapping, action validation, close lifecycle.
- `tests/integration/test_agent_loop.py` `TestStep6Network` (8): registry
  gating (hidden even when `enabled_tools` asks for it), blocked
  destination through a full turn, success + approval paths, browser
  fail-closed, `_release_turn_resources` closes both resources.
- `tests/integration/test_ui_smoke.py` (+1): `/tools` listing per gate.
- `tests/integration/test_live_network.py` (3, opt-in): live public GET,
  truncation, loopback block.
- Offline suite: **448 passed, 8 skipped**.

---

## 6e. Step 7 — completed (memory + polish, Phase 7)

Shipped in `812869f`.  Spec refs: §6.14, §8 step 4, §15, §16 Phase 7.

### 6e.1 What was built

- **`memory/manager.py`** — `MemoryNote` (frozen dataclass) +
  `MemoryStore`: `save_note`/`get_note`/`update_note`/`delete_note`/
  `list_notes`/`count_notes` with size bounds (title 200, content 100 KB,
  16 tags), newest-first bounded listing, and FTS5 external-content
  search with sync triggers plus a bounded lexical `LIKE` fallback
  (`fts_available` flag degrades gracefully).  Notes are user-managed;
  the model has no note tools.
- **`memory/retrieval.py`** — `search_notes` (FTS → lexical fallback;
  empty query → nothing) and `build_memory_context` (token-budgeted
  snippets, ≤ 8 results, ≤ 400 chars each, top result trimmed rather
  than dropped, source ids attached).  Retrieved text is never policy.
- **Wiring** — `compose_system_prompt` gains `note_context`
  (`NoteContext`, composed after skills, labelled untrusted); `_note_context`
  in the loop gates on `[tools].memory` + store presence and degrades to
  no notes on any failure; `run_agent`/`_run_turn` gain `memory_store`
  (documented §6.3 extension); `build_model_messages` applies
  `compact_history` when `AgentConfig.max_context_tokens` is set and
  injects an omission marker.
- **Storage** — migration 2 (`notes` table + index, `SCHEMA_VERSION` 2);
  `SessionStore.rename_session` added.
- **UI** — `/notes [add|edit|del|search]` (id-prefix resolution),
  `/rename <title>`, `/sessions [del N]` (deleting the open session
  starts a fresh one), status-line `notes: N` counter in agent mode,
  `Services.memory` constructed at startup (DDL only — no workers).

### 6e.2 Verification

- `tests/unit/test_memory.py` (16): CRUD + bounds, tags, FTS search +
  injection-safety, lexical fallback + LIKE escaping, budgeted snippets,
  empty-query behaviour, degradation.
- `tests/unit/test_context_compaction.py` (12): no-op under budget,
  front-drop to budget, recent window, tool-group orphan protection,
  stray tool results, marker message, session-never-mutated.
- `tests/integration/test_agent_loop.py` `TestStep7Memory` (5): notes
  join the system prompt labelled untrusted, toggle-off skips them,
  no-store plain path, retrieval failure degrades, compaction bounds the
  model context while the session stays canonical.
- `tests/integration/test_ui_smoke.py` (+3): `/notes` CRUD, memory-off
  reporting, `/rename` + `/sessions` management.
- `tests/integration/test_performance.py` (3): startup RSS ceiling, tool
  latency, per-turn resource release.
- Offline suite: **487 passed, 8 skipped**.

### 6e.3 Measured performance (§15 — measured, not claimed)

Measured on this box (Python 3.14, Textual 8.2.8), offline:

| Metric | Value | Ceiling asserted |
|---|---|---|
| Idle RSS after chat startup | ~54 MiB (≈2.5 MiB growth over interpreter baseline) | < 200 MiB total, < 120 MiB growth |
| `read_file` tool latency | ~0.03 ms/call | < 1 s |
| Per-turn network resource release | asserted (no client/worker survives a turn) | — |

Live-server metrics (TTFT, streaming t/s, agent-turn memory delta) were
measured against a running Basalt server during the acceptance pass —
see §6g.  UI responsiveness under load remains unmeasured offline and is
deliberately not claimed.

---

## 6f. Where the repo stands / optional follow-ups

All §16 phases are complete.  Nothing is blocked; these are optional:

- **Enable network tools** if wanted: `[tools].http`/`[tools].browser`
  in `config/settings.toml` (intentionally off until opted in).
- **Install Playwright** (`uv pip install playwright && playwright install
  chromium`) to exercise the browser worker adapter; until then browser
  tools fail closed (`browser_unavailable`) by design.
- **Live metrics**: measured during the acceptance pass (§6g) against a
  running server; re-run `test_live_performance.py` whenever the server
  or model changes.
- **Downloads/quarantine** if a download path is ever added (§6e.1 note
  in §3 above).
- **Session export formats**: `/export` writes Markdown; JSON export is a
  possible small addition.

---

## 6g. Acceptance pass (post-Step 7, `be32a51`)

Final verification against spec §15 (testing/acceptance), §17
(engineering rules), and §18 (definition of done), run against a live
Basalt server on `127.0.0.1:8080` (model `qwen4-35b-a3b`).

### 6g.1 What changed

- **Live network tests skip honestly** when the target host has no DNS
  resolution (this sandbox has none) instead of failing; the loopback
  block test (no DNS needed) still runs.
- **New `tests/integration/test_live_performance.py`** (opt-in):
  measures TTFT, streaming rate, and agent-turn latency/RSS delta with
  generous regression ceilings.
- **Disconnect recovery now tested** (§15 "recover from server
  disconnects without losing the user's prompt" — previously only the
  start-up refusal path was tested):
  - client level: mid-stream `ReadError` → partial events preserved,
    then `ModelUnavailable` (`test_model_client.py`);
  - UI level: disconnect before content → turn rolls back, prompt
    restored to the box, nothing persisted; disconnect after partial
    content → partial answer kept with the error shown
    (`test_ui_smoke.py`).
- **Fix**: `_resolve_skill_contexts` filters disabled manifests before
  ranking, so a disabled skill can no longer consume an auto-select slot
  (the loader already refused to load it — this removes the wasted slot
  and warning noise).  Test: `test_auto_select_skips_disabled_skill`.

### 6g.2 Measured live performance (§15)

Against the local Basalt server (offline numbers in §6e.3):

| Metric | Measured | Ceiling asserted |
|---|---|---|
| Chat TTFT (first event) | 0.55 s | < 60 s |
| Chat content TTFT | 0.76 s | — |
| Streaming rate | ~74 chars/s | — |
| Agent turn (read_file, 2 inferences) | 1.1 s wall | < 180 s |
| Agent-turn RSS delta | 0.1 MiB | < 100 MiB |

Live suite result: `test_basalt_live.py` 5/5, `test_live_performance.py`
2/2, `test_live_network.py` 1/3 (2 DNS skips).  Offline suite:
**491 passed, 10 skipped**.

### 6g.3 §18 definition-of-done audit

- Fast local chat retained — chat mode streams directly; compaction is
  opt-in and agent-only.  ✅
- Multi-step agent tasks (filesystem, terminal, browser, HTTP) — all
  tool groups implemented and tested; browser/HTTP gated off by config
  until opted in.  ✅
- Shell always isolated by Bubblewrap, fails closed — `bwrap 0.13.1`
  present here; `test_sandbox_down_fails_closed_without_host_execution`
  uses a host canary to prove nothing runs on the host.  ✅
- Skills add/remove/enable/disable/select without core code — add/remove
  via skill roots; enable/disable via manifest `enabled` +
  `[skills].enabled`; select via `/skills`.  ✅ (auto-select fix above)
- System prompt editable without restart — `/system <text>` persists at
  runtime; `/workspace`, `/temp`, `/model` likewise.  ✅
- Permissions deterministic, visible, user-controlled — `/permissions`,
  `/tools`, audit log, approval binding tests.  ✅
- Sessions and user-approved notes persist locally — SQLite + `/notes`,
  `/sessions`, `/rename`.  ✅
- UI responsive — pilot-driven tests + performance ceilings; live load
  responsiveness not claimed.  ✅ (partial)
- Memory measured and bounded — §6e.3 + §6g.2.  ✅
- Sandbox/permission boundaries demonstrated by tests — `tests/sandbox/`
  adversarial suite + `tests/unit/test_permissions_policy.py`.  ✅
- No heavyweight agent framework — deps: textual, httpx, pytest only.  ✅

§17 rule 18 spot-check: every security claim above maps to an explicit
test (canary fail-closed, SSRF unit suite, approval binding, skill
isolation); nothing is claimed on the strength of code review alone.

---

## 6h. Review artifacts + usage docs (post-acceptance, `830587e`)

Two documentation artifacts were added after the acceptance pass.  No
runtime behaviour changed; the offline suite is still **491 passed,
10 skipped**.

### 6h.1 README "How to use"

`README.md` gained a `## How to use` section (placed after the overview,
before "Build steps"): requirements (Python 3.14, a Basalt server, `bwrap`,
optional Playwright), quick start, chat vs agent mode, a slash-command
table, configuration & safety gates (`[tools]`, `[permissions]`,
`[sandbox]`), and where config/data/workspace live.  The build-step
checklist and deviations sections are unchanged.

### 6h.2 All-in-one review copy (`local_agent_all_in_one.py`)

A single-file copy of the repo for review, produced by **simple raw
concatenation** — every file (code, docs, config, tests, scripts) appended
verbatim under a `# FILE: <path>` banner, in a plain path-walk order
(directories and files interleaved alphabetically).  The scope was widened
from ".py only" to **all files** so a large-LLM reviewer gets the full
context.  What a reviewer should know:

- **Read-only; not runnable by design** — not even valid Python.
  102 files / ~27,300 lines.  Nothing imports it and pytest does not
  collect it.
- **The modular package tree is canonical.**  Edit the real files, never
  this one.  It includes the tests and the legacy `bchat.py` (dead code)
  for completeness.
- **Regeneration is trivial** (concatenate a sorted path walk with banners,
  skipping `.git`/`.venv`/`__pycache__`/`.pytest_cache`/the output itself);
  the throwaway generator was deliberately not committed.  If the file goes
  stale, regenerate it from the tree rather than hand-editing it.

## 6i. Code-review backlog — progress (`8c4095c` … `995c1e9`)

The user-submitted review is captured verbatim in **`CODE_REVIEW_local-agent.md`**
(full findings + implementation guide).  It replaced the earlier `CODE_REVIEW.md`
status tracker in `8b8a58f`; that tracker's "Arguments & decisions" section
survives only in git history (`git show c4a7379:CODE_REVIEW.md`).  Note the
**Optimizations** list restarts numbering at `#1`, so "Optimization #8"
(the `rg` argument bug) ≠ "Bug #8" (`finish_reason == "length"`).

Commits landing review work (newest first):

- `995c1e9` — #22 follow-up: redaction must not corrupt source code in tool
  output.
- `393986f` — #24: skill content delimited; notes moved out of the `system`
  role into a labelled user-role message.
- `513da59` — approval-fingerprint hardening: TOCTOU re-check + fail-closed
  on unbound state.
- `51e00b3` — #23: tool output delimited; §14 redaction; `truncated` flag.
- `33fa6fd` — test gaps: `anyio_backend` pinned to asyncio, seeded fuzz for
  `_parse_patch` + `validate_tool_arguments`, UI `/load`+`/sessions` with tool
  messages, cross-turn structural bounds test.
- `5b4c14b` — cancel-during-approval coherence (#5/#40) + policy quick wins
  (#12 http-method risk, #22 embedded-secret scrubbing, #27
  `ask_before_commands`, #42 registry cleanup).
- `870f0d0` — suggested-order step 7 cleanup + quick wins (#41, #43, #44,
  #45, #46, #47, #48, #36) + real bug: env overrides now applied **last** so
  `LOCAL_AGENT_*` wins over `config/settings.toml`.
- `fdb20c9` — suggested-order step 6: #31 compaction counts fixed prompt
  overhead (system prompt + tool schemas + markers).
- `86cb3ff` — suggested-order step 5: #20 approval binds to file state
  (`state_fingerprint` hook; mismatch after approval → audited DENY).
- `729b4eb` — agent loop: #30 central `_cap_tool_results`, #11 aggregate-limit
  counts.
- `5175515` — model layer: Bug #8 (`finish_reason == "length"` message), Bug #7
  (SSE `stop_event` race), Optimizations #10 + #11.
- `4ff66a6` — HANDOVER §6i documentation.
- `bf63a87` — CODE_REVIEW: mark quick wins done + add Arguments & decisions.
- `289b9a1` — **security quick wins** (#17, #21, #25), see §6i.1.
- `be1f73c` — add `CODE_REVIEW.md` (verbatim review + status tracking).
- `21b03bb` — suggested-order step 4: sandbox memory limit (#18) + browser
  navigation SSRF guard (#14).
- `1676aca` — fix `search_files` `rg` argument handling (literal `-` queries +
  determinism; review "Optimization #8").
- `8c4095c` — review fixes: coherent tool-call state (#1), `tool_call_id`
  persistence (#2), agent-mode reload rendering (#3/#38), orphaned `tool_calls`
  on stop paths (#9/#10), regen removes the whole last turn (#35).

### 6i.1 Security quick wins (`289b9a1`)

Tier-1 (small, no ripple) security gaps, one test each (spec §17 rule 18):

- **#21 audit log** (`permissions/policy.py`): `record_audit_event` opens the
  log `os.open(O_WRONLY|O_CREAT|O_APPEND, 0o600)` + `chmod 0o600` (owner-only
  regardless of umask; repairs a pre-existing looser log), plus a 5 MiB size
  cap with bounded rotation (`audit.log.1`…`.5`, oldest dropped).  Writes stay
  best-effort (`OSError` swallowed) so auditing never breaks the loop.
- **#25 skills roots** (`config_loader/loader.py`): `validate_config` **warns**
  when a `[skills].roots` entry resolves inside a `[workspace].allowed_roots`
  root — a skill root in the agent-writable workspace would let file writes
  plant/alter skills injected into the system prompt (skill injection).
  Warning not error; roots `.resolve()`d before the containment check.
- **#17 atomic write** (`tools/editing.py`): `atomic_write_text` `lstat`s the
  target right before `os.replace` and refuses a symlink.  Defense in depth
  (callers resolve first).  Hardlinks deliberately unchecked — `os.replace`
  swaps the directory entry, leaving the shared inode and other hardlinks
  intact.

Suite after these: **515 passed, 10 skipped** (was 510).  Suite after all
review work through `33fa6fd`: **664 passed, 10 skipped**.

### 6i.2 Rejected review items (false positives)

- **#4** — `_finish_agent_turn` rollback is correct (`pre_count` captured after
  the user message is appended; rollback deletes only post-prompt messages).
- **#6** — the `:800` default was originally judged "not a typo", but it
  moved to `:8080` in `8b8a58f` anyway (matching the running server).

### 6i.3 Still open / next

All suggested-order steps (1–7), every no-design-discussion fix, and the
two untrusted-content design items (#23 `51e00b3`, #24 `393986f`) are
**done**.  Remaining work needs a focused design decision first:

- **Ripple-effect:** #18 remainder (bwrap `--new-session`, `--cap-drop ALL`,
  `--unshare-cgroup`, seccomp; silent `prlimit` skip, `rlimit_fsize is None`).
- **Architectural security:** #13 (SSRF DNS-rebinding → custom `httpx`
  transport pinning IP + SNI), #15 (run Chromium under bwrap — the `"browser"`
  profile is dead code), #19 (`workspace-network` egress control).
- **Deferred by decision:** #28 session-scoped approval grants
  (per-action-only is deliberate), #29 approval countdown, #32 token-estimate
  calibration, #33 `ctx_total` from the model's real context length, #34
  model-connect retry/backoff, #37 parallel tool exec (parallel-safe
  low-risk only, by design), #39 streaming tool-call args, #49 non-text tool
  content.
- **Optimizations #1–#7, #9:** not worth it without profiling evidence; the
  RAM-first design already bounds the hot paths.

## 6j. Post-backlog work (`87f03e4` … `3cfe719`)

- `87f03e4` — README rewritten as a full setup + configuration guide.
- `8b8a58f` — port correction: `model.base_url` default `:800` → `:8080`
  (dataclass + `settings.toml` + tests); the `CODE_REVIEW.md` status tracker
  was replaced by `CODE_REVIEW_local-agent.md` (full review + implementation
  guide); added the `HK` launcher and the `bash-usage` starter skill; the
  all-in-one was regenerated in the same commit.
- `6315069` — sandbox: `[sandbox].path_roots` / `ld_roots` config keys, GPU
  sysfs fix, `scripts/install.sh` (Harness-K installer: user-level config +
  `~/.local/bin/harness-k` launcher).
- `3cfe719` — defaults refresh: `model.temperature` 0.2 → 0.8;
  `app.max_context_tokens` 100,000 → 262,144 (matches the server's 256K
  `n_ctx`; supersedes the review's P-03 "24–32k" advice — KV-cache tuning is
  left to the server); README port references fixed.
- `69c4ecb` + `e3ef51b` — `/tools` mode-awareness fix (§8) and the
  all-in-one regen that followed.
- Cleanup (post-`1462157`): removed `scripts/HK` — superseded by the
  `harness-k` launcher that `scripts/install.sh` generates (HK hardcoded
  this machine's root; the generated launcher also passes the user config
  and detects `$HOME/.venv`); the README launcher section now documents
  `install.sh`; `main.py` argparse prog/version renamed `HK` →
  `harness-k`.
- All-in-one scope widened to **every file** in the repo (not just `.py`):
  102 files / ~27,300 lines, for a large-LLM reviewer (§6h.2).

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

## 8. `/tools` mode-awareness fix

`/tools` used to print `Enabled tools: …` from the `[tools]` config gates
regardless of mode — so a chat-mode user (the default) saw a listing that
looked like live capability while chat mode actually sends **no tools at
all** to the model (`_run_generation` calls `stream_chat_completion`
without `tools=`).

Fix (`ui/chat.py`):

- `_configured_tool_names()` — pure config-gate listing (mode-independent).
- `_enabled_tool_names()` — thin wrapper: returns `[]` unless
  `self.mode == "agent"`.
- The `/tools` branch is mode-aware: agent mode keeps
  `Enabled tools: …`; chat mode says
  `Chat mode: no tools are enabled (tools only run in agent mode).
  Configured for agent mode: …` (or `…; none configured either)`).

Invariant: **`/tools` never enables tools and never mutates config or mode
in any mode**; in chat mode it never reports them as enabled.  Tests:
`test_tools_command_in_chat_mode_reports_no_enabled_tools`,
`test_chat_mode_request_carries_no_tools` (wire-level: no `tools` kwarg on
the chat-mode request), plus the extended network-gate test — all in
`tests/integration/test_ui_smoke.py`.