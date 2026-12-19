# local-agent

A local, general-purpose **agent harness**: a Textual chat TUI in front of an
OpenAI-compatible (Basalt) streaming model server, with a sandboxed shell,
permission-checked file tools, skills, and user-managed memory notes. It is
built to [`local_agent_harness_spec.md`](local_agent_harness_spec.md) (the
single-file prototype it migrated from lives in [`legacy/bchat.py`](legacy/bchat.py)).

Everything runs locally: your model server, your files, your shell sandbox.
Nothing is sent anywhere except to the model endpoint and (optionally) the
public web via the gated `http`/`browser` tools.

## Contents

- [Features](#features)
- [Requirements](#requirements)
- [Setup](#setup)
- [Pointing at a model server](#pointing-at-a-model-server)
- [Configuration](#configuration)
  - [How configuration works](#how-configuration-works)
  - [Annotated `settings.toml`](#annotated-settingstoml)
  - [Section reference](#section-reference)
  - [Environment overrides](#environment-overrides)
- [Sandbox (bubblewrap)](#sandbox-bubblewrap)
- [Running the app](#running-the-app)
  - [Chat mode vs Agent mode](#chat-mode-vs-agent-mode)
  - [Slash commands](#slash-commands)
  - [Keybindings](#keybindings)
- [Permissions & approvals](#permissions--approvals)
- [Skills](#skills)
- [Notes (memory)](#notes-memory)
- [Where things live](#where-things-live)
- [Troubleshooting](#troubleshooting)
- [Development & tests](#development--tests)
- [Security model](#security-model)

## Features

- **Two modes** — streaming **Chat** (no tools) and **Agent** (bounded,
  permission-checked tool loop) in one TUI.
- **Sandboxed shell** — `run_command` always runs inside [bubblewrap](https://github.com/containers/bubblewrap)
  and **fails closed**: if the sandbox is unavailable the tool is disabled,
  never falling back to the host.
- **File tools** — `read_file`, `list_directory`, `search_files`,
  `write_file`, `edit_file`, `apply_patch`; atomic writes, strict workspace
  authorization, all-or-nothing patch application, diff previews in approvals.
- **Permissions & audit** — risk-classified actions, an in-UI Approve/Deny
  prompt, and a redacted audit log of every decision.
- **Skills** — declarative instruction bundles (`SKILL.toml`) composed into
  the system prompt; they never enable tools or change policy.
- **Network tools (opt-in)** — `http_request` and an isolated browser, both
  off by default, SSRF-guarded to public destinations, RAM-bounded.
- **Memory notes** — user-managed, FTS5-searchable snippets retrieved as
  labelled-untrusted context (never as policy).
- **Context compaction** — budget-aware history projection for the model
  request; the stored session is never truncated.

## Requirements

| Component | Needed for | Notes |
|---|---|---|
| **Python 3.14+** | everything | `requires-python = ">=3.14"` |
| **Model server** | chat & agent | Any OpenAI-compatible **streaming** server. Default `http://127.0.0.1:8080`. |
| **`bwrap`** (bubblewrap) | `run_command` | Without it the terminal tool fails closed (`sandbox_unavailable`). |
| **Playwright + Chromium** | `browser` tools | Optional; both groups are off by default. |

Runtime dependencies (`textual`, `rich`, `httpx`) are installed from
`pyproject.toml`. There are no other required services — sessions, notes and
the audit log live in a local SQLite database and files.

## Setup

```sh
# 1. Get the code
git clone https://github.com/Kunal19xx/Harness-K.git
cd Harness-K

# 2. Create a virtual environment and install
python -m venv .venv
.venv/bin/pip install -e ".[dev]"          # needs a package index
# — or, offline, reusing system packages —
# uv venv .venv --system-site-packages

# 3. (Optional but recommended) install the sandbox
#    Debian/Ubuntu:  sudo apt install bubblewrap
#    Fedora:         sudo dnf install bubblewrap
#    Arch:           sudo pacman -S bubblewrap
#    Alpine:         sudo apk add bubblewrap

# 4. (Optional) browser tools
.venv/bin/pip install playwright && .venv/bin/playwright install chromium

# 5. Launch
.venv/bin/python main.py
```

On first launch the app creates its data directory
(`~/.local/share/local-agent` by default) and opens a new session. If the
sandbox or a skill root is missing you'll see a startup warning; the affected
capability simply degrades (see [Troubleshooting](#troubleshooting)).

## Pointing at a model server

The harness speaks the OpenAI chat-completions **streaming** protocol. Point
`[model].base_url` at any compatible server and set `[model].model` to the id
it serves.

```toml
[model]
base_url = "http://127.0.0.1:8080"     # your server
model   = "qwen4-35b-a3b"             # the model id it serves
```

The bundled default assumes a **Basalt** server on `127.0.0.1:8080`. Override
the endpoint without editing the file with `LOCAL_AGENT_BASE_URL` (see
[Environment overrides](#environment-overrides)). You can also switch models
at runtime with `/model <name>`.

## Configuration

### How configuration works

- The file is **`config/settings.toml`** (pass a different path as
  `main.py`'s first argument). It is pure TOML data — no Python, no
  expressions are evaluated.
- **Precedence:** documented defaults < `config/settings.toml` < environment
  overrides. Delete a key to fall back to its default.
- **Never put secrets in the config file.** There is no secret substitution;
  credentials belong in your environment or model server.
- Values are validated at startup. Structural problems (bad TOML, wrong
  types) are fatal; semantic/range problems are reported as actionable
  warnings/errors so one bad value never hides the rest.

### Annotated `settings.toml`

```toml
# ── Model ──────────────────────────────────────────────────────────────
[model]
base_url = "http://127.0.0.1:8080"   # OpenAI-compatible streaming endpoint
model = "qwen4-35b-a3b"             # model id served by the endpoint
temperature = 0.8                   # 0.0–2.0, or null for the server default
request_timeout = 900               # seconds; must be > 0

# ── Application ────────────────────────────────────────────────────────
[app]
data_dir = "~/.local/share/local-agent"  # sessions DB, audit log, skills
default_mode = "chat"                    # "chat" | "agent"
max_context_tokens = 262144              # history budget; > 0

# ── Agent loop limits ──────────────────────────────────────────────────
[agent]
max_steps = 20                       # max reasoning steps per turn
max_tool_calls = 30                  # max tool calls per turn
max_parallel_tools = 2               # concurrent tool calls; >= 1
tool_timeout_seconds = 30            # per-tool bound; > 0
max_tool_output_chars = 20000        # per-result cap; > 0
max_aggregate_tool_output_chars = 60000  # per-turn cap; >= per-result cap
max_repeated_identical_calls = 2     # loop breaker for identical calls
approval_timeout_seconds = 120       # how long an approval prompt waits
# max_memory_context_tokens = 1000   # retrieval budget for notes (default 1000)
# max_context_tokens = ...           # overrides [app].max_context_tokens for the loop

# ── Workspace (file-tool authorization) ────────────────────────────────
[workspace]
default_root = "~/Agents/workspace"   # primary workspace; relative paths resolve here
# §6 extras (absolute paths, validated): read_roots are readable by the read
# tools; write_roots are writable by the write tools (subject to write_denylist).
#read_roots = []
#write_roots = []
#write_denylist = [".git", ".hg", ".svn", ".vscode", ".idea", ".envrc",
#                  ".bashrc", ".zshrc", ".profile", ".gitconfig", ".ssh"]

# ── Sandbox (shell isolation) ──────────────────────────────────────────
[sandbox]
enabled = true                 # master switch; false disables run_command (no host fallback)
default_profile = "workspace"  # "workspace" | "workspace-network" | "browser"
network = false                # true also permits the workspace-network profile
# M-07: the former require_bwrap knob was removed — the terminal tool
# fails closed per call when bwrap is missing (no host fallback), so a
# severity-only knob did nothing.

# ── Permissions ────────────────────────────────────────────────────────
[permissions]
approval_mode = "ask"                  # "ask" | "auto" (authoritative for the loop)
allow_workspace_reads = true           # low-risk reads inside the workspace
ask_before_workspace_writes = true     # prompt before medium-risk writes
ask_before_commands = true             # prompt before high-risk commands
deny_privilege_escalation = true       # hard-deny sudo/su/etc.

# ── Skills ─────────────────────────────────────────────────────────────
[skills]
enabled = true
roots = ["~/.local/share/local-agent/skills", "./skills"]  # earlier roots win
auto_select = false                    # auto-pick <= 3 lexical matches per turn

# ── Tool gates ─────────────────────────────────────────────────────────
[tools]
filesystem = true    # read_file / list_directory / search_files / write / edit / patch
terminal = true      # run_command (requires the sandbox)
browser = false      # isolated browser (opt-in; needs Playwright)
http = false         # http_request (opt-in; SSRF-guarded)
memory = true        # retrieve user notes into context
```

### Section reference

**`[model]`**

| Key | Default | Meaning |
|---|---|---|
| `base_url` | `http://127.0.0.1:8080` | OpenAI-compatible streaming endpoint (http/https). |
| `model` | `qwen4-35b-a3b` | Model id sent with each request. |
| `temperature` | `0.8` | Sampling temperature, `0.0`–`2.0`, or `null` for server default. |
| `request_timeout` | `900` | Per-request timeout in seconds. |

**`[app]`**

| Key | Default | Meaning |
|---|---|---|
| `data_dir` | `~/.local/share/local-agent` | Where the SQLite DB, audit log and skills live. |
| `default_mode` | `chat` | Startup mode: `chat` or `agent`. |
| `max_context_tokens` | `262144` | History token budget for compaction. |

**`[agent]`** — loop bounds. All must be positive unless noted. See the
annotated file above for each key; `approval_mode` is owned by `[permissions]`
and synced into the agent at load time.

**`[workspace]`**

| Key | Default | Meaning |
|---|---|---|
| `default_root` | `~/Agents/workspace` | Primary workspace; relative paths resolve here. |
| `read_roots` | `[]` | §6: extra directories readable by the read tools. |
| `write_roots` | `[]` | §6: extra directories writable by the write tools. |
| `write_denylist` | H-07 default | Single path-component names that block writes anywhere. |

**`[sandbox]`**

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `true` | Master switch. `false` disables `run_command` (fail closed). |
| `default_profile` | `workspace` | Which profile new shells use. |
| `network` | `false` | Also permit the `workspace-network` profile. |

**`[permissions]`**

| Key | Default | Meaning |
|---|---|---|
| `approval_mode` | `ask` | `ask` prompts for risky actions; `auto` allows them. |
| `allow_workspace_reads` | `true` | Allow low-risk reads inside the workspace. |
| `ask_before_workspace_writes` | `true` | Prompt before medium-risk writes. |
| `ask_before_commands` | `true` | Prompt before high-risk commands. |
| `deny_privilege_escalation` | `true` | Hard-deny escalation attempts (`sudo`, `su`, …). |

**`[skills]`**

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `true` | Enable skill discovery/composition. |
| `roots` | data-dir `skills/`, `./skills` | Search roots; earlier entries win on name collisions. |
| `auto_select` | `false` | Auto-pick up to 3 lexical skill matches per turn. |
| `default_enabled` | `[]` | M-11: skill names pre-selected at startup; `/skills` toggles adjust them for the session. Unknown names are ignored with a logged diagnostic. |

Starter skills ship in `./skills`: `bash-usage` (how to use `run_command`
well), `python-venv` (project virtualenv, torch/CUDA notes) and
`code-review`. Add your own under `~/.local/share/local-agent/skills/`
(one folder per skill: `SKILL.toml` + the markdown it names).

**`[tools]`** — per-group gates. `browser` and `http` are **off by default**.
A disabled group's tools are not offered to the model.

### Environment overrides

Environment variables win over every file layer:

| Variable | Overrides | Notes |
|---|---|---|
| `LOCAL_AGENT_BASE_URL` | `[model].base_url` | Legacy alias: `BCHAT_URL`. |
| `LOCAL_AGENT_WORKSPACE` | `[workspace].default_root` | Workspace root. |
| `LOCAL_AGENT_DATA_DIR` | `[app].data_dir` | Data directory. |

(`LOCAL_AGENT_MODEL` is read only by the opt-in live tests.)

## Sandbox (bubblewrap)

Shell commands run inside a bubblewrap container and **fail closed**. Profiles
declare policy only (network, writable roots, env allowlist):

| Profile | Network | Workspace | Use |
|---|---|---|---|
| `workspace` (default) | isolated (`--unshare-net`) | writable | everyday shell |
| `workspace-network` | host-visible | writable | explicit opt-in via `[sandbox].network = true` |
| `browser` | enabled | none | browser worker |

A network namespace is **not** egress filtering — prefer an explicit
destination policy for anything sensitive. The sandbox capability is probed
once at startup; `/sandbox` reports the result. There is no host fallback: if
`bwrap` is missing or `[sandbox].enabled = false`, `run_command` is denied.

## Running the app

```sh
.venv/bin/python main.py                    # uses config/settings.toml
.venv/bin/python main.py path/to/other.toml # explicit config file
```

### Chat mode vs Agent mode

- **Chat** (default, `/chat`) streams the model's answer; no tools are loaded.
- **Agent** (`/agent`) lets the model call tools (read/write files, run
  commands, …) in a bounded, permission-checked loop.

### Slash commands

`/help` lists them live in the prompt. The main ones:

| Command | Does |
|---|---|
| `/new`, `/load [n]` | new chat / load a saved session |
| `/sessions [del N]` | list saved sessions; delete #N |
| `/rename <title>` | retitle the open session |
| `/export` | export the transcript to Markdown |
| `/model <name>` | switch model |
| `/chat`, `/agent` | switch mode |
| `/tools` | list tools; tools only run in agent mode (chat mode lists them as agent-configured) |
| `/skills [name]` | list skills / toggle selection |
| `/notes [add\|edit\|del\|search]` | user-managed memory notes (bare `/notes` lists) |
| `/sandbox`, `/workspace`, `/permissions` | show sandbox / workspace / permission state |
| `/system <text>`, `/temp <0-2\|off>` | runtime system prompt / temperature |
| `/collapse` | collapse the thinking block |

### Keybindings

| Key | Action |
|---|---|
| `Esc` | stop the current generation |
| `Ctrl+T` | fold/unfold the thinking block |
| `Ctrl+R` | regenerate the last answer |
| `Ctrl+Y` | copy the reply |
| `Ctrl+K` | copy the last code block |
| `Ctrl+N` | new chat |
| `PageUp` / `PageDown` | scroll |
| `y` / `n` | approve / deny a pending approval prompt (M-10) |

The `y`/`n` keys work when an approval prompt is focused (it auto-focuses
when it appears) and as a fallback while any approval is pending — but never
while you are typing in the input box, where `y`/`n` insert characters as
usual.

## Permissions & approvals

Every tool action is classified **low / medium / high** risk and checked
against `[permissions]`:

- **low** (reads in the workspace) — allowed when `allow_workspace_reads`.
- **medium** (workspace writes) — allowed in `auto` mode, else prompted when
  `ask_before_workspace_writes`.
- **high** (commands, browser/HTTP) — escalation is hard-denied; otherwise
  gated by `ask_before_commands`.

In `ask` mode a risky action surfaces an **Approve/Deny** prompt in the UI with
a diff preview where relevant. Approval binds to the exact displayed action
*and* the file state at preview time — if the file changes after you approve,
the call fails instead of writing over your new content. Every decision is
audited to `<data_dir>/audit.log` (redacted, owner-only, rotated).

**M-10 friction reducers:** the prompt auto-focuses, so `y` approves and `n`
denies without the mouse. Write-family approvals (`write_file`, `edit_file`,
`apply_patch`) additionally offer **"Always in <dir>"**: the resolved target
directory is remembered **for this session only** (in memory, never
persisted) and later writes under that exact directory skip the prompt.
The scope is bound to the authorized write roots (workspace + `[workspace]
write_roots`), applies only to write tools, and is cleared by `/new`,
`/load` or deleting the open session.

## Skills

A skill is a declarative instruction bundle, never executable code. Each lives
in `<root>/<name>/SKILL.toml`:

```toml
name = "code-review"
version = "1.0.0"
description = "Review code changes for bugs, clarity, and security issues."
entry_instruction = "instructions.md"   # relative path inside the skill dir
tools = ["read_file", "search_files"]   # advisory metadata only
tags = ["code", "review", "quality"]
enabled = true
```

- Discovery reads metadata only; instruction loading is size-bounded and
  root-contained (symlink/traversal escapes rejected).
- A skill's `tools` list is **suggestions** — loading a skill never enables
  tools or changes policy.
- Manage selection with `/skills`; with `[skills].auto_select` on, up to 3
  lexical matches are chosen per turn (explicit `/skills` selection wins).
- Keep skill roots **outside** every workspace root, or workspace writes could
  plant/alter skills (the loader warns if a root is inside a workspace).

A sample skill ships in `./skills/code-review`.

## Notes (memory)

Notes are **user-managed** memory snippets, created/edited/deleted via
`/notes` (never by the model), stored in the app SQLite database (FTS5, with a
bounded lexical fallback). When `[tools].memory` is on, relevant notes are
retrieved per agent turn, bounded by `max_memory_context_tokens`, and injected
as **labelled-untrusted user content** — never as system policy, and never
able to override the safety policy. An empty query retrieves nothing.

## Where things live

| Path | Contents |
|---|---|
| `./config/settings.toml` | configuration |
| `~/.local/share/local-agent/local-agent.db` | sessions, notes (SQLite) |
| `~/.local/share/local-agent/audit.log` | redacted permission audit (rotated) |
| `~/.local/share/local-agent/skills/` | default skill root |
| `~/Agents/workspace/` | default workspace root |

Override the data directory with `LOCAL_AGENT_DATA_DIR`.

The database uses versioned migrations (`SCHEMA_VERSION` in
`storage/database.py`). Migration 3 adds `messages.tool_call_id` with an
`ALTER TABLE`; SQLite cannot undo that automatically — to downgrade to
schema v2, run `ALTER TABLE messages DROP COLUMN tool_call_id;`
(SQLite ≥ 3.35) on a copy of the database. Older binaries ignore the
extra column, so downgrading the app usually needs no database change.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Sandbox unavailable: terminal commands are disabled` | `bwrap` missing or `[sandbox].enabled = false`. Install bubblewrap or re-enable. The tool fails closed — nothing runs on the host. |
| `browser_unavailable` | Playwright/Chromium not installed. `browser` is off by default anyway. |
| `http`/`browser` tools missing | `[tools].http` / `[tools].browser` are `false`. Set them to `true`. |
| Startup warning about a skill root | The root doesn't exist yet; skills just won't be discovered there. |
| Warning: skill root inside workspace | Move the root outside the workspace roots (`default_root`, `read_roots`, `write_roots`) (skill-injection risk). |
| Warning: root does not exist yet | Create the directory, or point the key elsewhere. |
| Config error on launch | Fix the reported TOML/type problem; structural issues are fatal, range issues are listed together. |
| Model connection errors | Check `[model].base_url` points at a running OpenAI-compatible server. |

## Development & tests

```sh
.venv/bin/python main.py               # run the TUI
.venv/bin/python -m pytest             # offline suite (no server needed)
```

`main.py` accepts `--help`, `--version`, a positional settings path, and
`--workspace DIR` (the flag form of `LOCAL_AGENT_WORKSPACE`; the flag wins).

**CI note (L-08):** `tests/sandbox/` runs real bubblewrap commands when
`bwrap` and the kernel namespaces are available, and skips otherwise — the
suite stays green without sandbox support, but sandbox regressions would
go unnoticed. Install `bubblewrap` on CI runners and allow unprivileged
user namespaces for full coverage.

### The `harness-k` launcher

`scripts/install.sh` sets up the harness for use from any directory:

```sh
git clone https://github.com/Kunal19xx/Harness-K.git
cd Harness-K && scripts/install.sh
```

It installs:

- `~/.config/harness-k/settings.toml` — user-level configuration
- `~/.local/bin/harness-k` — launcher; the workspace is the directory you
  run it from (refuses `$HOME` and `/`)
- `~/.local/share/harness-k/` — data dir (sessions, skills)

Make sure `~/.local/bin` is on your PATH (for fish:
`fish_add_path $HOME/.local/bin`), then run `harness-k` from any project
directory; remaining arguments pass through to `main.py`.

The installer deliberately does **not** create a venv, run sudo/pacman, or
modify the system Python: it reuses `$HOME/.venv` when usable, else system
`python3`, and tells you what is missing otherwise (`bubblewrap` is
required — `run_command` fails closed without it). Install-time knobs:
`HARNESS_K_BASE_URL` (default `http://127.0.0.1:8080`) and
`HARNESS_K_MODEL`. If the TUI crashes and leaves the terminal in raw mode,
type `reset`.

Async tests use the installed `anyio` pytest plugin. A regular
`pip install -e ".[dev]"` works once a package index is reachable.

Live-server tests are opt-in and skipped by default:

```sh
LOCAL_AGENT_LIVE=1 LOCAL_AGENT_BASE_URL=http://127.0.0.1:8080 \
    .venv/bin/python -m pytest tests/integration/test_basalt_live.py
```

`local_agent_all_in_one.py` is a generated, concatenated review copy of the
tree (not importable); regenerate it with the project's generator if you need
it in sync.

## Security model

- **Fail closed everywhere** — missing sandbox, disabled tool group, or an
  unwired approval handler disables the capability; it never falls back to the
  host or to silent execution.
- **Workspace confinement** — file tools resolve paths against
  `[workspace].default_root` plus the §6 `read_roots`/`write_roots`; traversal,
  symlink escape and absolute-target patches are rejected. Writes are atomic
  (temp file + `os.replace`).
- **SSRF-guarded network** — `http`/`browser` reach **public** destinations
  only; loopback, private, link-local (incl. cloud metadata), CGNAT,
  multicast and reserved ranges are blocked, and the destination is
  re-validated on every redirect hop.
- **Untrusted content is delimited** — tool output, skills and notes are
  wrapped in defanged markers so the model treats them as data, not policy.
- **Secrets are scrubbed** — high-precision credential shapes are redacted
  from tool output and audit records before persistence or model context.
- **Approval binds to state** — a risky call is bound to the file fingerprint
  shown at preview time; drift after approval fails the call.

See [`HANDOVER.md`](HANDOVER.md) for the build log, measured performance
numbers, and the recorded deviations from the spec.