# local-agent

Local general-purpose agent harness around a Textual chat UI, built to
`local_agent_harness_spec.md` (the single-file prototype it migrated from
lives in `legacy/bchat.py`).

- **Runtime:** Python 3.14, asyncio, Textual TUI
- **Model:** Basalt (OpenAI-compatible streaming), `http://127.0.0.1:800`
- **Isolation:** Bubblewrap (`bwrap`) for all shell execution; fails closed
- **Storage:** SQLite + ordinary files under `~/.local/share/local-agent`

## How to use

### Requirements

- Python 3.14+ and a reachable **Basalt** (OpenAI-compatible) streaming
  server.  Default endpoint `http://127.0.0.1:800` (see
  `config/settings.toml`); override with `LOCAL_AGENT_BASE_URL` (and
  `LOCAL_AGENT_WORKSPACE` for the workspace root).
- **`bwrap`** (bubblewrap) on PATH for the `run_command` tool.  Without it
  the terminal tool fails closed (`sandbox_unavailable`) — nothing runs on
  the host.
- Optional: **Playwright** (`uv pip install playwright && playwright
  install chromium`) for the browser tools; otherwise they fail closed
  (`browser_unavailable`).  `http`/`browser` are off by default anyway.

### Quick start

```sh
uv venv .venv --system-site-packages          # offline: reuse system pkgs
.venv/bin/python main.py                      # launch the chat TUI
# — or —
python -m venv .venv && .venv/bin/pip install -e ".[dev]"   # needs an index
```

### Chat mode vs Agent mode

- **Chat** (default, `/chat`) streams the model's answer; no tools loaded.
- **Agent** (`/agent`) lets the model call tools (read/write files, run
  commands, …) in a bounded, permission-checked loop.

### Commands

`/help` lists them live in the prompt.  The main ones:

| Command | Does |
|---|---|
| `/new`, `/load [n]` | new chat / load a saved session |
| `/sessions [del N]` | list saved sessions; delete #N |
| `/rename <title>` | retitle the open session |
| `/export` | export the transcript to Markdown |
| `/model <name>` | switch model |
| `/chat`, `/agent` | switch mode |
| `/tools` | list enabled tools (reflects `[tools]` gates) |
| `/skills [name]` | list skills / toggle selection |
| `/notes [add\|edit\|del\|search]` | user-managed memory notes (bare `/notes` lists) |
| `/sandbox`, `/workspace`, `/permissions` | show sandbox / workspace / permission state |
| `/system <text>`, `/temp <0-2\|off>` | runtime system prompt / temperature |
| `/collapse` | collapse the thinking block |

### Configuration & safety

- Edit `config/settings.toml` (never put secrets there).  Key gates:
  `[tools]` toggles each tool group (`browser`/`http` default **off**);
  `[permissions].approval_mode` (`ask`/`auto`); `[sandbox].require_bwrap`.
- High-risk actions (workspace writes, commands, browser/HTTP) show an
  in-UI **Approve/Deny** prompt in `ask` mode; every decision is audited to
  `<data_dir>/audit.log`.
- Shell always runs **inside bubblewrap** and fails closed; network tools
  only reach **public** destinations (SSRF-guarded).

### Where things live

- Config: `./config/settings.toml`, or the path passed as `main.py` argv.
- Data (sessions, notes, audit log): `~/.local/share/local-agent`
  (override: `LOCAL_AGENT_DATA_DIR`).
- Workspace root: `~/Agents/workspace` (configurable under `[workspace]`,
  or override with `LOCAL_AGENT_WORKSPACE`).

## Build steps

Implemented step by step; each step's tests must pass before the next
capability is enabled (spec §16, §17).

- [x] **Step 0 — Scaffold**: repo layout, typed contracts (§5), typed errors
      (§13), config loader + validation (§6.15/§12), example config/prompts,
      unit tests.
- [x] **Step 1 — Stabilize chat (Phase 1)**: async model client with SSE
      streaming + cancellation (§6.2), SQLite sessions (§6.13), app
      lifecycle (§6.1), migrate `bchat.py` into `ui/` + `app/` preserving
      behavior.
- [x] **Step 2 — Tool protocol + read-only tools (Phase 2)**: registry +
      strict validation (§6.5), `read_file`/`list_directory`/`search_files`
      (§6.6), agent loop skeleton (§6.3), Chat/Agent modes.
- [x] **Step 3 — Bubblewrap terminal (Phase 3)**: sandbox profiles/argv/
      supervision (§6.8, §9), `run_command` (§6.7), approvals + audit
      (§6.12), adversarial isolation tests before enabling.  Shell runs only
      inside `bwrap` (private tmpfs, no network, cleared env, rlimits);
      high-risk actions surface an in-UI Approve/Deny prompt; capability is
      probed once at startup and reported via `/sandbox`.
- [x] **Step 4 — File modification (Phase 4)**: `write_file`/`edit_file`/
      `apply_patch` (§6.6), atomic writes (temp file + `os.replace`, mode
      preserved), strict workspace path authorization, all-or-nothing
      unified-diff application, and diff previews in the approval prompt
      (medium risk → Approve/Deny in ask mode).
- [x] **Step 5 — Skills + prompts (Phase 5)**: TOML skill manifests
      (`SKILL.toml`, strict schema), metadata-only discovery with root
      precedence, lexical ranking (§6.11), on-demand bounded loading, and
      composition of selected-skill instructions into the system prompt
      (§6.4/§10); `/skills` command + status-line indicator.  Skills never
      enable tools or change policy.
- [x] **Step 6 — Browser + HTTP (Phase 6)**: restricted `http_request`
      (§6.10) with a streaming, RAM-bounded client and SSRF/redirect
      destination filtering, plus a lazy isolated browser worker
      (§6.9) that fails closed without an engine.  Both groups are gated
      by `[tools].http`/`[tools].browser` (off by default).
- [x] **Step 7 — Memory + polish (Phase 7)**: user-managed notes with
      SQLite FTS5 (lexical fallback) and bounded, untrusted retrieval into
      the system prompt (§6.14), budget-aware context compaction (§8),
      session rename/list/delete + `/notes` UI commands, status-line note
      counter, and measured performance smoke tests (§15).
- [x] **Acceptance pass (post-Phase 7)**: live-server verification
      (§15 performance measured against a running Basalt), disconnect
      recovery tests (§15 "recover from server disconnects"), disabled
      skills filtered from auto-select, and a §17/§18 audit recorded in
      HANDOVER.md §6g.

## Documented deviations from the spec layout

- `errors.py` at the project root holds the shared typed-error hierarchy
  (§13); the spec lists no module for them.
- Spec §5 contracts live in area modules: `ChatMessage`/model events in
  `model/schemas.py`, `ToolCall`/`ToolResult`/`ToolSpec` in
  `tools/protocol.py`, `AgentConfig`/`AgentState` in `agent/state.py`
  ("small modules may be consolidated", §3).
- `AgentConfig` gains optional fields with spec §8 defaults
  (`max_aggregate_tool_output_chars`, `max_repeated_identical_calls`,
  `approval_timeout_seconds`) plus `max_memory_context_tokens` (step 7,
  §6.14 retrieval budget, default 1000); §5 field order and semantics are
  unchanged.
- `[permissions].approval_mode` is authoritative and synced into
  `AgentConfig.approval_mode` at load time.
- Spec §6.13 lists session-store free functions; they are implemented as
  methods on `SessionStore` (injected `Database`) to avoid global mutable
  state (spec §17).
- Spec §6.3 signatures for `run_agent`/`execute_tool_calls` are extended
  with optional keyword parameters (`emit`, `policy`, `workspace`,
  `context`, `timeout_seconds`, `sandbox_config`, `skill_roots`,
  `skill_auto_select`, `tools_config`, `memory_store`) so the loop can stream UI events,
  receive the permission policy and authorized root, bound tool execution,
  resolve skills, gate network tools, and retrieve user notes; positional
  spec parameters are unchanged.
- The permission policy and the interactive approval prompt are implemented
  (Step 3): high-risk actions show an in-UI Approve/Deny prompt, every
  decision is audited, and approval binds to the exact displayed action +
  arguments.  With no handler wired (e.g. headless runs) approval fails
  closed with `approval_denied` rather than executing.
- `ToolActivityMsg.status` gains an `awaiting_approval` value (spec §6.3
  lists `tool_call/running/completed/failed`) so a pending approval renders
  distinctly in the chat.
- The permission audit log is configured at startup to
  `<data_dir>/audit.log` (spec §6.12, redacted).  Interactive command
  sessions exist but are disabled by default and not exposed as model tools.
  Long argument values (file content, patch text) are truncated so records
  stay minimal.
- `Tool` gains an **optional** `preview_change()` hook (step 4; a documented
  extension to the §5 protocol whose default returns no preview).  The
  agent loop uses it to attach a bounded, display-only diff to the approval
  request (`ApprovalRequest.preview`); a failed preview never blocks
  approval, and approval still binds to the exact arguments.
- `apply_patch` support is deliberately narrow: LF text only (CRLF is
  rejected), file creation (`--- /dev/null`) and modification; renames and
  deletions are rejected, absolute/traversal/symlink-escape targets are
  rejected, and the whole patch is validated and applied in memory before
  anything is written (all-or-nothing).
- Skills (step 5) are instruction bundles, never executable plugins:
  `SKILL.toml` uses a strict schema (unknown fields, traversal in
  `entry_instruction`, and malformed tool references are rejected);
  discovery reads metadata only; instruction loading is size-bounded and
  root-contained (symlink escapes rejected).  A skill's `tools` list is
  advisory display metadata — loading a skill never enables tools or
  changes permission policy.  Root precedence: earlier `[skills].roots`
  entries win on name collisions.  `[skills].auto_select` picks at most 3
  lexical matches per turn; explicit `/skills` selection always wins.
  Selection is per app session (in-memory).
- Network tools (step 6) are RAM-first and fail closed.  `http_request`
  streams responses in fixed chunks and stops at a hard byte cap (the full
  body is never buffered), follows at most a bounded number of redirects,
  and re-validates the destination on **every** hop.  Only `GET`/`HEAD`/
  `POST` are allowed; sensitive request headers (`Authorization`, `Cookie`,
  …) are rejected.  A shared, bounded-pool `httpx.AsyncClient` and the
  browser worker are cached on the per-turn `ToolContext` and released at
  turn end, so no connection pool or browser process lingers between turns.
- SSRF policy (§6.9/§6.10, §17 rule 12) allows `http`/`https` to **public**
  destinations only: loopback, private (RFC1918/ULA), link-local (incl. the
  cloud-metadata range), CGNAT, multicast, and reserved ranges are blocked;
  hostnames with any non-public resolved record are rejected outright.
  DNS-rebinding at connect time is a documented residual risk (per-hop
  revalidation shrinks the window; full pinning is future work).
- The browser worker (step 6) is lazy and isolated: it launches only when a
  browser tool is first used in a turn, uses a fresh headless context (never
  the user's profile or unrelated processes), and fails closed with
  `browser_unavailable` when no engine (Playwright) is installed — nothing
  falls back to the host.  Browser actions are high risk and route through
  the approval prompt in `ask` mode.
- Memory notes (step 7) are **app-level, user-managed** state: they are
  created/edited/deleted through `/notes` (never by the model), stored in
  the application SQLite database (migration 2), and retrieved per agent
  turn only when `[tools].memory` is on.  Retrieved snippets are bounded
  by `max_memory_context_tokens` and composed into the system prompt as
  labelled-untrusted user content — never as policy.  Spec §6.14 lists
  free functions; they are methods on `MemoryStore` (injected `Database`)
  plus `memory/retrieval.py` helpers, for the same no-global-state reason
  as `SessionStore`.
- Search uses **FTS5 external-content tables** with sync triggers when the
  SQLite build supports FTS5, and a bounded lexical `LIKE` fallback
  otherwise; FTS query terms are quoted (no syntax injection) and
  OR-joined with bm25 ranking.  An empty query retrieves nothing — memory
  is never dumped wholesale into a prompt.
- Context compaction (step 7) projects the session history through
  `compact_history` **for the model request only**: the canonical session
  in the store is never truncated.  Drops happen from the front in whole
  groups (an assistant tool-call message is never separated from its tool
  results), the trailing 8-message window is always kept, and a marker
  system message records how much was omitted.  Compaction is opt-in via
  `AgentConfig.max_context_tokens` (default `None` = off).
- Performance targets are **measured, not claimed** (§15): startup RSS,
  tool latency, and per-turn resource release are asserted with generous
  ceilings in `tests/integration/test_performance.py`; the measured
  numbers are recorded in HANDOVER.md.

## Development

```sh
uv venv .venv --system-site-packages   # offline: reuses system textual/rich/httpx/pytest
.venv/bin/python main.py               # run the chat TUI
.venv/bin/python -m pytest             # run tests (offline; no server needed)
```

Async tests use the already-installed `anyio` pytest plugin (no network
needed for `pytest-asyncio`).  A regular `uv pip install -e ".[dev]"`
works once a PyPI mirror is reachable.

Live-server tests (opt-in, skipped by default):

```sh
LOCAL_AGENT_LIVE=1 LOCAL_AGENT_BASE_URL=http://127.0.0.1:800 \
    .venv/bin/python -m pytest tests/integration/test_basalt_live.py
```

Environment overrides: `LOCAL_AGENT_BASE_URL` (legacy `BCHAT_URL`),
`LOCAL_AGENT_WORKSPACE` (workspace root), `LOCAL_AGENT_DATA_DIR`.
(`LOCAL_AGENT_MODEL` is only read by the opt-in live tests.)