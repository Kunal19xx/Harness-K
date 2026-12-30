# local-agent

A local, general-purpose **agent harness**: a Textual chat TUI in front of an
OpenAI-compatible (Basalt) streaming model server, with a sandboxed shell,
permission-checked file tools, skills, and user-managed memory notes. Built to
[`local_agent_harness_spec.md`](local_agent_harness_spec.md) (migrated from the
single-file prototype in [`legacy/bchat.py`](legacy/bchat.py)).

Everything runs locally; nothing leaves your machine except to the model
endpoint and (optionally) the public web via the gated `http`/`browser` tools.

**Features:** streaming Chat (no tools) + Agent (bounded, permission-checked
tool loop) in one TUI · bubblewrap-sandboxed shell that **fails closed** ·
atomic file tools with diff-preview approvals · risk-classified permissions
with a redacted audit log · declarative skills · opt-in SSRF-guarded
`http`/`browser` · FTS5 memory notes injected as untrusted context ·
budget-aware context compaction (stored sessions are never truncated).

## Requirements

- **Python 3.14+** with `textual`, `rich`, `httpx` (from `pyproject.toml`).
- **Any OpenAI-compatible streaming model server** (default
  `http://127.0.0.1:8080`).
- **`bwrap`** (bubblewrap) for `run_command` — without it the terminal tool
  fails closed (`sandbox_unavailable`), never falling back to the host.
- **Playwright + Chromium** only for the (off-by-default) `browser` tools.

Sessions, notes and the audit log live in a local SQLite database and files;
no other services are needed.

## Setup

```sh
git clone https://github.com/Kunal19xx/Harness-K.git
cd Harness-K
python -m venv .venv
.venv/bin/pip install -e ".[dev]"        # or offline: uv venv .venv --system-site-packages
# optional: sandbox + browser
sudo pacman -S bubblewrap                # Debian/Ubuntu: apt install bubblewrap
.venv/bin/pip install playwright && .venv/bin/playwright install chromium
.venv/bin/python main.py                 # launch
```

First launch creates the data dir (`~/.local/share/local-agent` by default)
and opens a new session. Missing sandbox/skill roots only degrade the
affected capability (see [Troubleshooting](#troubleshooting)).

### `harness-k` launcher (any directory)

`scripts/install.sh` installs `~/.config/harness-k/settings.toml`, a
`~/.local/bin/harness-k` launcher (workspace = the directory you run it from;
refuses `$HOME` and `/`) and `~/.local/share/harness-k/` (data). It reuses
`~/.venv` when usable, never creates one, and never runs sudo/pacman.
Knobs: `HARNESS_K_BASE_URL`, `HARNESS_K_MODEL`. The installer also picks the
sandbox default profile by detection: GPU devices present →
`workspace-gpu` (no address-space cap so `import torch` works, 8-thread
BLAS/OMP caps, sandbox-local caches, NVIDIA device nodes bound); otherwise
`workspace-network`. Ensure `~/.local/bin` is on PATH (`fish_add_path
$HOME/.local/bin` for fish), then run `harness-k` from any project directory;
extra args pass through to `main.py`.

## Configuration

- File: **`config/settings.toml`** (or pass another path as `main.py`'s first
  argument). Pure TOML — no expressions are evaluated. **Never put secrets
  here.**
- Precedence: documented defaults < `settings.toml` < environment overrides.
  Delete a key to restore its default.
- Validated at startup: structural problems are fatal; range problems are
  reported together as actionable warnings/errors.

```toml
[model]
base_url = "http://127.0.0.1:8080"   # OpenAI-compatible streaming endpoint
model = "qwen4-35b-a3b"             # model id served by the endpoint
temperature = 0.8                   # 0.0–2.0, or null for server default
request_timeout = 900               # seconds; > 0

[app]
data_dir = "~/.local/share/local-agent"  # sessions DB, audit log, skills
default_mode = "chat"                    # "chat" | "agent"
max_context_tokens = 262144              # history budget; > 0

[agent]                                 # loop bounds; all positive
max_steps = 20                          # reasoning steps per turn
max_tool_calls = 30                     # tool calls per turn
max_parallel_tools = 2                  # concurrent calls; >= 1
tool_timeout_seconds = 30
max_tool_output_chars = 8000            # per-result cap
max_aggregate_tool_output_chars = 30000 # per-turn cap
max_repeated_identical_calls = 2        # loop breaker
approval_timeout_seconds = 120

[workspace]
default_root = "~/Agents/workspace"   # primary workspace; relative paths resolve here
#read_roots = []    # extra dirs readable by read tools (and ro-bound into the sandbox)
#write_roots = []   # extra dirs writable by write tools (rw-bound only with bind_write_roots)
#write_denylist = [".git", ".hg", ".svn", ".vscode", ".idea", ".envrc",
#                  ".bashrc", ".zshrc", ".profile", ".gitconfig", ".ssh"]

[sandbox]
enabled = true                  # false disables run_command (no host fallback)
default_profile = "workspace"   # workspace | workspace-network | browser
network = false                 # true also permits the workspace-network profile
#bind_write_roots = false       # bind write_roots into the sandbox read-write
#python_profile = false         # allow workspace-python / workspace-gpu profiles
#path_roots = []                # ro-bound into sandbox AND prepended to its PATH (venv bin/)
#ld_roots = []                  # ro-bound AND prepended to LD_LIBRARY_PATH (CUDA/oneAPI libs)
protect_git = true              # .git/hooks + .git/config ro inside the sandbox

[permissions]
approval_mode = "ask"                # "ask" | "auto" (authoritative for the loop)
allow_workspace_reads = true         # low-risk reads inside the workspace
ask_before_workspace_writes = true   # medium-risk writes prompt
ask_before_commands = true           # high-risk commands prompt
deny_privilege_escalation = true     # hard-deny sudo/su/etc.

[skills]
enabled = true
roots = ["~/.local/share/local-agent/skills", "./skills"]  # earlier roots win
auto_select = false                  # auto-pick <= 3 lexical matches per turn
#default_enabled = []                # M-11: pre-selected skill names at startup

[tools]                             # per-group gates; disabled tools are not offered
filesystem = true                   # read/list/search/write/edit/patch
terminal = true                     # run_command (requires the sandbox)
browser = false                     # opt-in; needs Playwright
http = false                        # opt-in; SSRF-guarded
memory = true                       # retrieve user notes into context
```

Environment overrides (win over every file layer):

| Variable | Overrides |
|---|---|
| `LOCAL_AGENT_BASE_URL` (legacy `BCHAT_URL`) | `[model].base_url` |
| `LOCAL_AGENT_WORKSPACE` | `[workspace].default_root` |
| `LOCAL_AGENT_DATA_DIR` | `[app].data_dir` |

(`LOCAL_AGENT_MODEL` is read only by the opt-in live tests.)

## Sandbox (bubblewrap)

| Profile | Network | Workspace | Use |
|---|---|---|---|
| `workspace` (default) | isolated | writable | everyday shell |
| `workspace-network` | host-visible | writable | opt-in via `[sandbox].network = true` |
| `browser` | enabled | none | browser worker |

A network namespace is **not** egress filtering. Capability is probed once at
startup; `/sandbox` reports it. No host fallback exists. Extra directories
become visible via `read_roots` (ro), `write_roots` (rw, with
`bind_write_roots`), `path_roots` (ro + PATH) and `ld_roots` (ro +
LD_LIBRARY_PATH), always at the same absolute path (venv scripts contain
absolute paths). `protect_git` additionally forces `.git/hooks` and
`.git/config` read-only inside the sandbox.

## Running the app

```sh
.venv/bin/python main.py                     # config/settings.toml
.venv/bin/python main.py path/to/other.toml  # explicit config
# main.py also accepts --help, --version, --workspace DIR (flag wins over env)
```

**Chat** (default, `/chat`) streams answers with no tools. **Agent** (`/agent`)
runs the bounded, permission-checked tool loop.

### Slash commands (`/help` lists them live)

| Command | Does |
|---|---|
| `/new`, `/load [n]`, `/sessions [del N]` | new chat / load session / list & delete |
| `/rename <title>`, `/export` | retitle / export transcript to Markdown |
| `/model <name>` | switch model |
| `/chat`, `/agent` | switch mode |
| `/tools` | list tools (they only run in agent mode) |
| `/skills [name]` | list / toggle skills |
| `/notes [add\|edit\|del\|search]` | memory notes (bare `/notes` lists) |
| `/sandbox`, `/workspace`, `/permissions` | show state |
| `/yolo` | toggle session-wide auto-approval (reads/writes/commands; privilege escalation still denied). In memory only — cleared by `/new`, `/load` or deleting the session |
| `/system <text>`, `/temp <0-2\|off>` | runtime system prompt / temperature |
| `/collapse` | collapse the thinking block |

### Keybindings

| Key | Action |
|---|---|
| `Esc` | stop generation |
| `Ctrl+T` / `Ctrl+R` | fold/unfold thinking / regenerate last answer |
| `Ctrl+Y` / `Ctrl+K` | copy reply / last code block |
| `Ctrl+N` | new chat |
| `PageUp` / `PageDown` | scroll |
| `y` / `n` | approve / deny a pending approval (M-10) |

`y`/`n` work while an approval prompt is focused (it auto-focuses) or as a
fallback while any approval is pending — never while typing in the input box.

## Permissions & approvals

Actions are classified **low / medium / high** risk and checked against
`[permissions]`: low (workspace reads) allowed when `allow_workspace_reads`;
medium (workspace writes) allowed in `auto`, else prompted; high (commands,
browser/HTTP) gated by `ask_before_commands`, escalation hard-denied.

In `ask` mode a risky action shows an **Approve/Deny** prompt with a diff
preview. Approval binds to the exact displayed action *and* the file state at
preview time — if the file changes afterwards, the call fails instead of
overwriting your new content. Every decision is audited to
`<data_dir>/audit.log` (redacted, owner-only, rotated).

Write-family approvals (`write_file`, `edit_file`, `apply_patch`) offer
**"Always in <dir>"**: the resolved directory is remembered **for this
session only** (never persisted); later writes under it skip the prompt.
Scope is bound to the authorized write roots, applies only to write tools,
and is cleared by `/new`, `/load` or deleting the session.

## Skills

A skill is a declarative instruction bundle, never executable code:
`<root>/<name>/SKILL.toml` + the markdown it names.

```toml
name = "code-review"
version = "1.0.0"
description = "Review code changes for bugs, clarity, and security issues."
entry_instruction = "instructions.md"
tools = ["read_file", "search_files"]   # advisory metadata only
tags = ["code", "review", "quality"]
enabled = true
```

- Discovery reads metadata only; instruction loading is size-bounded and
  root-contained (symlink/traversal escapes rejected).
- A skill's `tools` list is **suggestions** — loading never enables tools or
  changes policy.
- `/skills` manages selection; with `auto_select` on, up to 3 lexical matches
  are picked per turn (explicit selection wins).
- Keep skill roots **outside** every workspace root, or workspace writes could
  plant/alter skills (the loader warns otherwise).

Starter skills ship in `./skills`: `bash-usage`, `python-venv`,
`code-review`. Add your own under the data-dir `skills/`.

## Notes (memory)

User-managed snippets (`/notes` — never written by the model), stored in the
app SQLite database (FTS5 with bounded lexical fallback). With
`[tools].memory` on, relevant notes are retrieved per agent turn (bounded by
`max_memory_context_tokens`) and injected as **labelled-untrusted user
content** — never policy, never able to override safety.

## Where things live

| Path | Contents |
|---|---|
| `./config/settings.toml` | configuration |
| `~/.local/share/local-agent/local-agent.db` | sessions, notes (SQLite) |
| `~/.local/share/local-agent/audit.log` | redacted permission audit (rotated) |
| `~/.local/share/local-agent/skills/` | default skill root |
| `~/Agents/workspace/` | default workspace root |

Override with `LOCAL_AGENT_DATA_DIR`. The database uses versioned migrations
(`SCHEMA_VERSION` in `storage/database.py`); migration 3 added
`messages.tool_call_id` via `ALTER TABLE` — to downgrade to schema v2 run
`ALTER TABLE messages DROP COLUMN tool_call_id;` (SQLite ≥ 3.35) on a copy.
Older binaries ignore the extra column.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Sandbox unavailable: terminal commands are disabled` | `bwrap` missing or `[sandbox].enabled = false`. Fails closed — nothing runs on the host. |
| `browser_unavailable` | Playwright/Chromium not installed (browser is off by default). |
| `http`/`browser` tools missing | `[tools].http` / `[tools].browser` are `false`. |
| Skill-root warnings | Root missing (skills just won't load there), or root inside a workspace (move it out — injection risk). |
| Config error on launch | Fix the reported TOML/type problem; issues are listed together. |
| Model connection errors | Check `[model].base_url` points at a running server. |
| TUI crashed, terminal in raw mode | Type `reset`. |

## Development & tests

```sh
.venv/bin/python -m pytest             # offline suite (no server needed)
LOCAL_AGENT_LIVE=1 LOCAL_AGENT_BASE_URL=http://127.0.0.1:8080 \
    .venv/bin/python -m pytest tests/integration/test_basalt_live.py   # opt-in live tests
```

Async tests use the installed `anyio` pytest plugin.
**CI note (L-08):** `tests/sandbox/` runs real bubblewrap commands when
available and skips otherwise — install `bubblewrap` and allow unprivileged
user namespaces on CI runners for full coverage.

`local_agent_all_in_one.py` is a generated single-file **review copy** of the
source tree (valid, importable Python; not for running). Regenerate it with
the project's generator after source changes.

## Security model

- **Fail closed everywhere** — missing sandbox, disabled tool group, or an
  unwired approval handler disables the capability; never host fallback.
- **Workspace confinement** — paths resolve against `default_root` plus
  `read_roots`/`write_roots`; traversal, symlink escape and absolute-target
  patches are rejected; writes are atomic (temp file + `os.replace`).
- **SSRF-guarded network** — `http`/`browser` reach **public** destinations
  only; loopback, private, link-local (incl. cloud metadata), CGNAT,
  multicast and reserved ranges are blocked; re-validated on every redirect.
- **Untrusted content is delimited** — tool output, skills and notes are
  wrapped in defanged markers: data, not policy.
- **Secrets are scrubbed** — credential shapes are redacted from tool output
  and audit records before persistence or model context.
- **Approval binds to state** — drift between preview and execution fails
  the call.

See [`HANDOVER.md`](HANDOVER.md) for the build log, measured performance
numbers, and recorded deviations from the spec.
