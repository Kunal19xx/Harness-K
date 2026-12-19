# local-agent: Code Review + Implementation Guide

Audience: an implementer (human or LLM). Follow the steps literally.
This document contains NO code on purpose. Every change is described by file, function and behavior.

---

## 0. Rules for the implementer

1. Make ONE change at a time. Run the whole test suite after each change. Fix tests that encode old behavior only when this document says so.
2. Never weaken a safety property: fail-closed sandbox, no host execution fallback, deterministic permission policy, model output and tool output are untrusted data.
3. Do not touch `legacy/bchat.py`. Edit modules, never the all-in-one review copy.
4. When a section says "config key", add it to the dataclass in `config_loader/loader.py`, to `validate_config`, to `config/settings.toml`, and to a unit test in `tests/unit/test_config_loader.py`.
5. Path names below are relative to the project root (`local-agent/`).

---

## 1. Overall verdict

Strong points: fail-closed design, bounded everything, deterministic permission policy, atomic writes bound to approval fingerprints, strict argument validation, good test coverage, careful untrusted-data delimiting.

Weak points: several real bugs in agent mode (stale session settings, model/temperature ignored, answer text merging across steps, work silently rolled back), a sandbox too bare to run real tools (no `/proc`, tight rlimits), config keys that are declared but unused (`allowed_roots`, `default_profile`), one security gap in the HTTP tool (proxy env), and performance costs that hurt local-model prompt caching.

Scorecard (1-5): security 4, correctness 3, performance 3, UX 3, test quality 4, maintainability 4.

---

## 2. Findings, ordered by severity

Format: ID, location, problem, fix.

### HIGH

**H-01 `ui/chat.py` `_persist_settings` leaves the in-memory session stale.**
`/system`, `/temp`, `/model` write to SQLite only. `run_agent` reads `session.model` and `session.settings` from the in-memory `Session` object. Result: in agent mode these commands are ignored until the session is reloaded. Also `on_status_event` changes `self.model` without updating the session.
Fix: in `_persist_settings`, after the DB update succeeds, also set `self.session.model` and `self.session.settings_json` (JSON string of the same dict). Also update the session model inside `on_status_event` when it changes `self.model`. Add an integration test: set `/temp 0.9` in agent mode, assert the fake model client receives temperature 0.9.

**H-02 `ui/chat.py` `_consume_model_event` merges text from all agent steps into one bubble.**
Every step's content and reasoning deltas are appended to the same `AssistantMsg`. Intermediate lines like "let me read the file" are glued to the final answer with no separator, while storage keeps them as separate assistant messages. Reloading a session shows something different from the live view.
Fix: in agent mode, when an `AgentStep` event with a higher step number arrives, finalize the current bubble and start a new `AssistantMsg` (or at minimum insert a visible separator and reset thinking). Simplest rule: one bubble per model step; delete empty bubbles at the end.

**H-03 `ui/chat.py` `_finish_agent_turn` discards completed work when the final answer is empty.**
If the turn ends with no answer text (max_steps hit, aggregate output limit, model error after tool calls) the code deletes every message of the turn and removes widgets, while files may already have been written to disk. The history then has no memory of the side effects.
Fix: only roll back when NO tool call executed in the turn (`state` counters or inspect `session.messages[pre_count:]` for tool messages). If tools ran, keep the messages, show the error in the meta line, and keep the prompt out of the box.

**H-04 `tools/terminal.py` + `config_loader/loader.py` network profile can never be selected.**
`[sandbox].network = true` adds `workspace-network` to `allowed_profiles`, but the tool schema enum contains only `workspace`, and `validate_tool_arguments` rejects anything else before `execute` runs.
Fix: make the schema enum list every model-selectable profile name (`workspace`, `workspace-network`, plus any new ones from section 7) and keep the real gate in `execute` (the `allowed_profiles` check, which already exists). Update `tests/unit/test_terminal_tool.py::test_disallowed_profile_denied` (it still passes, since execution-time denial remains).

**H-05 `tools/http.py` `_default_client` trusts environment proxies.**
`httpx.AsyncClient` defaults to `trust_env=True`: it honors `HTTP_PROXY`, `ALL_PROXY`, `NO_PROXY`, and netrc credentials. The module docstring claims none are inherited. A proxy also bypasses the SSRF checks because the proxy resolves the hostname.
Fix: construct the client with environment trust disabled. Add a unit test that sets `HTTPS_PROXY` in the environment and asserts the client has `trust_env` false.

**H-06 Sandbox cannot run real workloads.**
`sandbox/bubblewrap.py` `build_bwrap_argv`: no `/proc` mount, `/etc` entirely absent, `rlimit_as` 4 GiB, `rlimit_nproc` 1024 (counts per real UID, so a busy desktop can make `fork` fail inside the sandbox).
Fix (details in section 7): add a proc mount, selectively bind a few `/etc` files read-only, raise or disable the address-space cap for a python profile, raise the process cap to at least 4096.

**H-07 Workspace writes can plant host-executed code.**
`write_file`, `edit_file`, `apply_patch` and the writable sandbox bind may touch `.git/hooks/*`, `.git/config`, `.envrc`, `.vscode/tasks.json`, `Makefile`, shell rc files. These run later on the host when the user uses git or an editor.
Fix: add a write deny list in `tools/editing.py` (one helper used by all three tools and by patch target validation): any path component equal to `.git`, `.hg`, `.svn`, `.vscode`, `.idea`, plus names `.envrc`, `.bashrc`, `.zshrc`, `.profile`, `.gitconfig`, `.ssh`. Return error code `path_denied`. Make the list a config key so the user can relax it. Same list applies to new write roots (section 6).

### MEDIUM

**M-01 `agent/context.py` token estimate ignores tool-call arguments.**
`estimate_message_tokens` and `compact_history` count only `content`. An assistant message carrying a large `write_file` argument has empty content but is sent in full. Budget is under-estimated, so real prompts exceed the configured limit.
Fix: add the serialized size of `metadata["tool_calls"]` to the per-message estimate in both places (they duplicate the formula; create one shared helper and call it from both).

**M-02 `agent/loop.py` repeated-call guard kills the whole turn and punishes legitimate re-reads.**
Third identical call ends the turn as failed. Reading the same file before and after editing it counts as identical. Fix: reset `repeat_counts` whenever any write tool (risk medium or high, state-changing) succeeds; and instead of failing the turn on the limit, return a synthetic tool error to the model ("identical call repeated, change approach") and fail only if the model repeats it again.

**M-03 `agent/loop.py` `should_continue` off-by-one UX.**
`state.step >= max_steps` is checked when the model asks for tools, so the final step can never execute tools and the model gets no chance to summarize. Fix: when the limit is reached, do one last model request with tools disabled and an appended system note asking for a summary of progress; then return completed-with-warning rather than failed.

**M-04 `tools/filesystem.py` `ReadFileTool` can fail on valid UTF-8 files.**
The byte range `[offset, offset+limit)` can cut a multibyte character at either end; strict decode then returns `binary_file`. Fix: decode with tolerance at the boundaries (drop an incomplete trailing sequence, skip leading continuation bytes) and report the real byte count consumed so paging continues correctly.

**M-05 `tools/terminal.py` `_format_result` can hide stderr.**
Stdout and stderr are each cut to `max_chars`, then the whole text is cut again; with large stdout the error text is lost exactly when it matters. Fix: allocate the budget (for example 60% stdout, 40% stderr), keep head and tail of each stream, and always show the tail of stderr.

**M-06 Memory retrieval is noisy.**
`memory/manager.py` `_fts_match_query` ORs the first 8 words including stopwords ("the", "how", "do"), so unrelated notes get injected every turn. Fix: drop a small stopword list and words shorter than 3 characters; require at least one remaining term; optionally require bm25 rank below a threshold.

**M-07 Config keys that do nothing.**
`workspace.allowed_roots` (only validated), `sandbox.default_profile` (terminal tool hardcodes `workspace`), `sandbox.require_bwrap` (only changes the notification severity), `permissions.deny_privilege_escalation` partially. Fix: either wire them (allowed_roots is the basis of section 6) or delete them from config and docs. Do not leave dead safety-looking knobs.

**M-08 `tools/http.py` redirect semantics.**
A 301/302/303 after POST should become GET without a body; the code resends the same method and body. Fix: on 301/302/303 switch to GET and drop body; keep method for 307/308.

**M-09 Browser tool is not sandboxed and only guards document navigations.**
`PlaywrightWorker` launches Chromium on the host. The `browser` sandbox profile exists but is unused. Page JavaScript (fetch, XHR, WebSocket, images) can reach `127.0.0.1` and LAN services; only top-level documents are checked. Keep `[tools].browser = false`. If you ever enable it: route all request types through the policy, and run the browser under bubblewrap with the `browser` profile. Verify whether redirected document requests re-enter the route handler.

**M-10 Approval friction.**
Each write needs a mouse click on Approve; there are no key bindings and no "allow this tool for the session". Fix: add keybindings (`y` approve, `n` deny when an approval prompt is focused or pending) and an optional "approve all edits under this path for this session" choice, stored in memory only and bound to the exact write roots.

**M-11 `/skills` selection is not persisted.**
`_enabled_skills` lives only in memory. Fix: add `[skills].default_enabled` (list of names) to config and initialize `_enabled_skills` from it.

### LOW

- **L-01** `config_loader/loader.py` default `base_url` is `http://127.0.0.1:800` (port 800). The legacy file used 8080. Verify this is intentional; likely a typo in code defaults and tests.
- **L-02** `permissions/policy.py` `classify_tool_action` substring markers (for example "stat" matches "status_report"). Safe today because the registry risk is max-merged, but fix by matching whole underscore-separated words.
- **L-03** `ui/chat.py` agent mode never updates `ctx_used` from usage events, so the status line shows only the approximate estimate.
- **L-04** `skills/loader.py` `_find_manifest` re-runs full discovery for every skill loaded. Discover once per turn and pass the list in.
- **L-05** `ToolSpec` has group `memory` but no memory tools exist. Fine, but document it.
- **L-06** `storage/database.py` migration 3 uses `ALTER TABLE`; migrations run inside `executescript`, which commits implicitly. Acceptable; add a downgrade note in docs.
- **L-07** `main.py` has no `--help`, `--workspace`, or `--version` flags (useful for the HK launcher, section 5).
- **L-08** Tests hardcode an assumption that the process has bwrap; fine because they skip, but add a CI note.

### Positive notes (do not regress)

Zero-width-space defanging of delimiters; fingerprint binding with a second check immediately before write; closing orphan tool calls; central output cap plus secret scrubbing; symlink refusal in atomic write; skill root vs workspace overlap warning; process-group kill and reap in `supervise_process`.

---

## 3. Skills: how to add them, and the "bash skill" question

### 3.1 Is a bash skill available?

No skill named bash exists. Skills are text instructions only. The ability to run shell commands is the TOOL `run_command` (file `tools/terminal.py`). It is already registered in `agent/loop.py` `default_registry`, listed in `ui/chat.py` `_enabled_tool_names` when `[tools].terminal` is true (default true), runs under bubblewrap with no network, and needs approval for every call in ask mode.

To use it: start the app, type `/agent`, type `/sandbox` and confirm it says ready. If it says unavailable, install `bubblewrap` and make sure unprivileged user namespaces are allowed.

A "bash skill" is still worth writing as instructions telling the model HOW to use `run_command` well (see 3.3).

### 3.2 How to add any skill (no restart needed, discovery runs every turn)

1. Create the user skill root once: `~/.local/share/local-agent/skills/` (the config lists it first; if it does not exist the app shows a startup warning).
2. Inside it create a folder whose name equals the skill name. Name rules: lowercase letters, digits and hyphens only, must start with a letter or digit.
3. Put two files in that folder:
   - `SKILL.toml` containing these keys and nothing else (unknown keys are rejected): `name` (same as folder), `version` (string), `description` (one sentence, used for ranking), `entry_instruction` (file name of the markdown, relative, no `..`, no leading slash), optional `tools` (list of tool names, advisory only), optional `tags` (list of strings), optional `enabled` (true/false), optional `max_instruction_chars` (1 to 200000, default 20000).
   - the markdown file named by `entry_instruction`. It must not be a symlink pointing outside the folder.
4. In the app: `/agent` first (skills are ignored in chat mode), then `/skills` to list, then `/skills <name>` to toggle. The selection is in memory and resets when the app exits (fix M-11 to persist).
5. Alternative: set `[skills].auto_select = true` in settings; the top 3 lexical matches to your message are loaded automatically. Matching uses name, tags and description, so write good tags.
6. Never place the skills root inside the workspace (the validator warns: agent writes could plant skill text that lands in the system prompt).

Hard facts for the implementer: a skill NEVER grants a tool. If a skill needs a tool that is not enabled, the user must enable it in `[tools]`.

### 3.3 Suggested starter skills (write these as markdown instruction files)

- `bash-usage`: when to use `run_command`; always work relative to the workspace; no network; commands time out at 30s default; prefer `rg`, `ls`, `python` scripts; show exit codes; never chain destructive commands; read output tail for errors.
- `python-venv`: absolute path of the venv interpreter, never run pip install (no network), how to check imports, where torch lives (fill in after section 7).
- `code-review`: already exists in `skills/`.

### 3.4 How to add a NEW TOOL (different from a skill)

Four places must change, or the model never sees it:
1. New class in `tools/` implementing `spec`, `execute` (and `preview_change`/`state_fingerprint` if it mutates).
2. Register it in `agent/loop.py` `default_registry` (gate by a `[tools]` flag if network or risky).
3. Add its name to `ui/chat.py` `_enabled_tool_names` (this list is hardcoded; this is the most common forgotten step).
4. Add the config toggle in `ToolsConfig`, and make sure the tool name contains a word that `classify_tool_action` understands, otherwise it is classified high (safe default).

---

## 4. Optimizations: making it snappy and light

Ordered by payoff. Measure before and after with the existing perf tests plus a manual stopwatch.

### 4.1 Prompt cache preservation (biggest win for local models)

Local servers (llama.cpp style) reuse the KV cache only for an identical prompt prefix. Two things currently break it every turn:

- **P-01 `agent/context.py` `build_model_messages`:** the retrieved-notes message is inserted right after the system prompt, before history. It changes with every user message, so the whole history is re-processed each turn. Fix: place the notes message AFTER the history (just before the newest user message or appended at the end), keeping the prefix (system + history) stable.
- **P-02 `compact_history` sliding window:** once over budget, each new message shifts the window by one group, changing the prefix every turn. Fix: hysteresis. When over budget, trim down to about 70% of budget in one go, so the prefix then stays stable for many turns. Put the compaction marker at a stable position.
- **P-03 context budget:** default `max_context_tokens` is 100000. On a local 35B-A3B model a cache miss at that size is very slow. Set a working default of 24k to 32k for agent mode in `config/settings.toml`.
- **P-04** verify the server sends cache reuse by default; if the request payload field for prompt caching is needed by your server build, add it in `model/client.py` `stream_chat_completion` payload (check your server docs).
- **P-05** tighten tool output caps: `max_tool_output_chars` 20000 and aggregate 60000 are large. Try 8000 and 30000.

### 4.2 UI rendering

- **P-06 `ui/messages.py` `AssistantMsg.render_now` and `ui/chat.py` `tick`:** every 0.12s the entire answer is re-parsed as Markdown, which is quadratic over long answers. Fix options in order of preference: (a) while streaming, update only a plain `Static` with the text and render Markdown once at `final=True`; (b) throttle Markdown updates to every 0.5s; (c) if your Textual version provides a Markdown streaming/append API, use it.
- **P-07** only run the `tick` timer while `generating` is true (start in `begin_generation`, stop in finish paths) so idle CPU is zero.
- **P-08 `_render_session`:** mounts every message of the session as a widget on startup and on `/load`. Render only the last 30 messages and add a `/more` command to load older ones.
- **P-09 `set_status` and `_note_count`:** runs a SQL count on every status refresh in agent mode. Cache the count; refresh it only after `/notes` commands.

### 4.3 Startup

- **P-10 `app/application.py` `create_application`:** awaits the bubblewrap capability probe (a subprocess, up to 8 seconds) before the UI appears. Move it to a background task started in `ChatApp.on_mount`; store the result on `services.sandbox_check`; the terminal tool already fails closed while it is `None`... verify that: when `None`, `tools/terminal.py` falls back to its own blocking probe, so first command may stall once. Acceptable, or make the tool return "sandbox check pending, retry".
- **P-11 lazy imports:** `agent/loop.py` imports browser and http tool modules at import time even when disabled. Import them inside `default_registry` only when the flag is on. Use the interpreter import-time profiling option once to find the top 5 slow imports and lazy-load those.
- **P-12** discover skills with a small cache keyed by directory modification times (see L-04) instead of reading every manifest each turn.
- **P-13** SQLite: set a larger page cache and in-memory temp store pragmas in `storage/database.py`; `load_session` loads full metadata including thinking text for every message, so lazy-load thinking only when a bubble is expanded (optional).

### 4.4 RAM

- Keep `[tools].browser` off. It is the single largest RAM consumer.
- The HTTP client and browser worker are already released per turn. Keep it.
- The sandbox address-space cap is a RAM guard, but see H-06: replace it for the python profile with a cgroup-free alternative: a per-profile `rlimit_data` or a process-count cap, or simply rely on the model's own limits; document the tradeoff.

---

## 5. Executable: type `HK` in Konsole and the TUI opens

The app is a terminal UI, so the terminal you type in IS the UI. You only need a command named `HK` on PATH. Do NOT pip-install the project in its current shape (reason below).

### 5.1 Preferred: launcher script

1. Make sure `~/.local/bin` exists and is on PATH (check by printing PATH in Konsole; on most distros it already is; if not, add the line to the shell startup file of the shell actually used: bash profile/bashrc, zsh `.zshrc`, or fish config).
2. Create a file named exactly `HK` (uppercase) in `~/.local/bin/`.
3. File content, line by line:
   - line 1: bash shebang.
   - line 2: strict mode (exit on error, unset var error).
   - line 3: set a variable `ROOT` to the absolute path of the project folder.
   - line 4: if the first argument is `--here`, set the environment variable `LOCAL_AGENT_WORKSPACE` to the current directory and shift the argument. Before that, refuse (print message, exit 2) when the current directory is `$HOME` or `/`.
   - line 5: `exec` the venv interpreter at `ROOT/.venv/bin/python` (adjust to the real venv path) with `ROOT/main.py` and all remaining arguments passed through.
4. Mark it executable (user execute bit).
5. Open a new Konsole tab, type `HK`. Add an optional lowercase symlink `hk` pointing to `HK`.

Why this is safe with the current code: `PROJECT_ROOT` is computed from the module file location, so config, prompts and `./skills` resolve correctly regardless of the current directory.

### 5.2 Optional extras

- KDE launcher: create a `.desktop` file in `~/.local/share/applications/` with Name, Terminal set to true, Exec set to the full path of `HK`. Or make a Konsole profile whose Command field is `HK`.
- Terminal cleanliness: if the TUI crashes the terminal may stay in raw mode; tell the user to type `reset`. Optionally have the launcher run `reset` after the interpreter exits (so do not use `exec` in that variant).

### 5.3 Why not `pip install` yet

Top-level package names `agent`, `app`, `config`... wait: the packages are `agent`, `app`, `config_loader`, `memory`, `model`, `permissions`, `sandbox`, `skills`, `storage`, `tools`, `ui`, plus module `errors`. Names like `app`, `tools`, `model`, `memory`, `errors` collide with other installed packages, especially when the venv includes system site-packages. Also `PROJECT_ROOT` assumes the source tree layout (settings.toml, prompts, skills). To make it installable later: move everything under a single package (for example `local_agent/`), ship `config/prompts` as package data, and add a console-script entry named `HK`. Until then use 5.1.

---

## 6. Letting the agent read and write extra directories

### 6.1 Current state (why it does not work today)

- Tools receive exactly one directory: `ToolContext.workspace`. `resolve_authorized_path` accepts only paths inside it.
- `[workspace].allowed_roots` is parsed and validated but no tool ever reads it.
- The argument validator (`tools/registry.py` `_path_unsafe`) REJECTS every absolute path for any parameter marked `format: path`, so the model cannot even ask for `/home/u/venv/...`.
- Symlinks are resolved before the containment check: a venv `bin/python` symlink to `/usr/bin/python3` resolves outside the venv and is denied.
- `list_directory` and the python search fallback skip directories named `venv`, `.venv`, `node_modules`, `build`, `dist`, `.git`, `__pycache__` when walking; the starting directory itself is not skipped.
- `read_file` refuses binary files (torch `.so` files are unreadable by design).

### 6.2 Design

Add two config lists under `[workspace]`:
- `read_roots`: absolute paths readable by file tools and (read-only) visible in the sandbox.
- `write_roots`: absolute paths writable by file tools. Not bound into the sandbox writable unless `[sandbox].bind_write_roots` is true (default false).

The primary workspace stays the default root for relative paths and the only sandbox working directory.

### 6.3 Step-by-step

1. **`config_loader/loader.py`:** add `read_roots` and `write_roots` (list of Path, default empty) to `WorkspaceConfig`; add `bind_write_roots` (bool, default false) to `SandboxConfig`. `_coerce` already handles list of Path.
2. **`validate_config`:** for every root: must exist (warn if not), must not be `/`, must not equal `$HOME`, must not be a parent of the data directory, of any skill root, or of `~/.ssh`, `~/.gnupg`, `~/.config`, `~/.local/share/local-agent`. Write roots additionally must not contain or equal any skill root and must not be inside `/usr`, `/etc`, `/boot`, `/opt` (hard error). Read roots may be inside `/usr` or `/opt` (read-only is fine).
3. **`tools/protocol.py`:** add `read_roots` and `write_roots` (tuples of resolved Paths) to `ToolContext`, default empty.
4. **`agent/loop.py`:** add two keyword parameters to `run_agent` and `_run_turn` (extra read roots, extra write roots) and put them on the `ToolContext`. In `ui/chat.py` `_run_agent_generation` pass them from `config.workspace`.
5. **`tools/filesystem.py`:** add a new function that resolves a path against a LIST of roots: relative paths resolve against the primary workspace; absolute paths are accepted only if the fully resolved path is inside one of the listed roots; error message lists the allowed roots (not hidden host details beyond that). Keep the old single-root `resolve_authorized_path` as a thin wrapper because `sandbox/bubblewrap.py` and tests use it.
6. **Read tools** (`read_file`, `list_directory`, `search_files`): use the roots list = workspace + read_roots + write_roots.
7. **Write tools** (`tools/editing.py`): use the roots list = workspace + write_roots only. Apply the H-07 deny list. For `apply_patch`, the `path` argument (base directory) may be in any write root; patch target paths inside the diff remain relative-only (keep that rule).
8. **`tools/registry.py` `_path_unsafe`:** stop rejecting a leading slash; KEEP rejecting `..` segments and drive or UNC forms. Containment is enforced by the resolver, which is the real guard. Update `tests/unit/test_registry.py::test_path_traversal_rejected` (absolute path case now passes validation) and add resolver tests for an absolute path inside and outside the roots.
9. **Fingerprints:** `state_fingerprint` in editing tools use the resolver; switch them to the roots-aware resolver so approval binding works for extra write roots.
10. **Approval prompt text:** show which root the target is in (for example prefix "[write root] ").
11. **Sandbox binds (only for `run_command`):** see section 7 step 3.
12. **UI:** extend `/workspace` to print the workspace plus all read and write roots. Add `/roots` if you want it separate.
13. **Tests:** containment of every root; symlink in a read root pointing outside is denied; write to read-only root is denied; deny-list names denied; `..` denied; the primary workspace still works with relative paths.

### 6.4 Symlink handling for venvs (important)

A venv is full of symlinks to the system interpreter and libs. Two ways to cope:
- Preferred: add the real targets as read roots too (system site-packages directory and the interpreter folder), found in 7.1.
- Do not disable the symlink resolution; that is the escape protection.

---

## 7. Reading and running the existing venv (system packages + torch)

Situation: a venv created with system site-packages (config file `pyvenv.cfg` inside it says so). Torch is some combination of: the venv's own site-packages, the system site-packages, and extra GPU or CUDA folders.

### 7.1 Discover the real locations (the implementer does this once, by hand, outside the agent)

In Konsole, using the venv interpreter, print: the interpreter path (and where it resolves), the list of `sys.path` entries, the torch module file location, and the torch library directory. Record every distinct parent directory. Expected set:
1. the venv folder itself (contains `pyvenv.cfg`, `bin`, `lib/pythonX.Y/site-packages`),
2. the system site-packages folder (under `/usr/lib/pythonX.Y/` on Arch),
3. optionally CUDA or vendor folders (for example `/opt/cuda`) if torch libraries link to them (check with the dynamic-linker dependency listing tool on torch's main shared library),
4. the model or dataset folders you want read.

### 7.2 Reading only (file tools)

Add (1), (2) and any data folders to `[workspace].read_roots`. Folder (2) is under `/usr`, which is not in the forbidden list for READ roots. Result: the agent can list and read `.py` files of torch and the venv. Binary `.so` files stay unreadable by design.

### 7.3 Running python with torch inside the sandbox

The sandbox already binds `/usr` and `/lib64`, so the system site-packages part is already visible. What is missing:

Step 1: **new profile `workspace-python`** in `sandbox/profiles.py`, declarative, frozen like the others:
- network off, workspace writable, extra read-only binds allowed,
- address-space limit disabled (None), because torch and CUDA reserve huge virtual ranges and a 4 GiB cap makes import fail,
- process limit 4096 or higher (see H-06),
- file-descriptor limit 4096 or higher is fine,
- a `fixed_env` mapping (new field) giving cache locations inside `/tmp` for torch and generic caches, and thread-count limits (OpenMP and MKL threads) so a command cannot take every core,
- timeouts default 120s, max 300s.

Step 2: **register the name** everywhere it is hardcoded: `VALID_PROFILES` in `config_loader/loader.py`, the profile enum in `tools/terminal.py` (H-04), `allowed_profiles` construction in `agent/loop.py` (add `workspace-python` when a new config flag `[sandbox].python_profile = true`).

Step 3: **extend `build_bwrap_argv`** (`sandbox/bubblewrap.py`) with two new optional parameters passed by the harness, never by the model: `ro_roots` and `rw_roots` (tuples of absolute paths).
- For each read-only root emit a read-only bind to the SAME absolute path inside the sandbox (use the try-variant that tolerates a missing source). Same path matters: venv scripts and `pyvenv.cfg` contain absolute paths.
- For each write root, only if `[sandbox].bind_write_roots` is true, emit a read-write bind at the same path.
- Add a `/proc` mount (bubblewrap supports it together with the pid namespace). Python multiprocessing, torch and many tools need it.
- Add read-only binds for a few `/etc` files only: `ld.so.cache`, `passwd`, `group`, `localtime`, `ld.so.conf` and its drop-in directory if present. Not the whole `/etc`.
- Do not use `--dev-bind` on the whole `/dev`.
- Apply each profile's `fixed_env` after the allowlist.
- `run_command` (`tools/terminal.py`) reads `ro_roots` and `rw_roots` from `context.extra` and passes them in; `agent/loop.py` fills `context.extra` from config.

Step 4: **GPU (optional, off by default)** as a separate profile `workspace-gpu`: same as python plus device binds for the NVIDIA device nodes and the DRI folder that exist on the host (bind only the ones that exist, using a helper that lists them at argv build time). Needs `/opt/cuda` style read roots if the user's torch uses them. Keep it off unless the user asks.

Step 5: **the model must call the venv interpreter by absolute path**; no activation. Put that path in the `python-venv` skill (section 3.3). Also tell the skill: no pip install (no network); results go to the workspace.

Step 6: **verify** (manual, in the app, agent mode):
1. `/sandbox` says ready.
2. Ask the agent to run the venv python and print the torch version using `run_command` with profile `workspace-python`. Approve it.
3. Ask it to list the torch package folder through `list_directory` using the absolute path (must work).
4. Ask it to write a file into a read root (must be denied) and into a write root (must show a diff and ask approval).
5. Ask it to read `~/.ssh` (must be denied).

### 7.4 Troubleshooting table

| Symptom inside sandbox | Likely cause | Fix |
|---|---|---|
| python fails: no such file | venv not bound at the same absolute path | add venv to `read_roots`; check `ro_roots` plumbing |
| import torch: cannot allocate memory | address-space cap | use `workspace-python` (cap None) |
| import hangs or fork fails | process cap or missing `/proc` | raise nproc, add proc mount |
| shared library not found | CUDA or vendor folder not bound | add as read root; check dependency list from 7.1 |
| user or home errors | no `/etc/passwd` | bind passwd and group read-only |
| writes land in workspace cache | HOME is the workspace | set cache env via `fixed_env` |
| file tool denies venv `bin/python` | symlink resolves outside the root | add the real target folder as read root |

---

## 8. Recommended implementation order

1. H-01, H-02, H-03 (UI correctness). Add tests.
2. H-04, H-05, M-08 (small tool fixes).
3. M-01, M-02, M-03, M-04, M-05 (loop and tool correctness).
4. Section 6 steps 1 to 13 (roots).
5. H-06 and section 7 (sandbox profile, `/proc`, `/etc` files, mounts).
6. H-07 (write deny list).
7. P-01, P-02, P-03 (prompt cache), then P-06, P-07, P-08, P-10.
8. Section 5 launcher.
9. Section 3.3 starter skills, M-11 persistence.
10. Remaining medium and low items.

## 9. Final checklist before calling it done

- Full test suite passes, including sandbox tests on a machine with bubblewrap.
- Manual run: `/agent`, read an extra root, write to a write root with approval, run torch import under `workspace-python`, run the denied cases from 7.3 step 6.
- `/sandbox`, `/workspace`, `/permissions` show consistent information.
- `HK` opens the TUI from any directory; `HK --here` uses the current directory as workspace and refuses in `$HOME`.
- Startup time before the prompt appears is noticeably shorter (compare with a stopwatch before and after P-10 and P-08).
- Second and later turns in a long session start streaming quickly (prompt cache working after P-01 and P-02).
