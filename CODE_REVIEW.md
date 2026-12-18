# local-agent — code review backlog

Prioritized review of the `local-agent` harness, submitted in-session and saved here as the
working backlog. **The review body below is verbatim.** A short status header is prepended for
tracking; per-item work is verified against source before editing (spec §17 rule 18: never claim
a security property is tested without an explicit test).

Note: the **Optimizations** list restarts numbering at `#1`, so "Optimization #8" (the `rg`
argument bug) is distinct from "Bug #8" (`finish_reason == "length"`). Items are cross-referenced
by category below to avoid collisions.

- Saved: 2026-12-18
- Progress so far: suggested-order **steps 1–7 complete** plus the **security quick wins**
  (#17, #21, #25 — commit `289b9a1`), the **model-layer and agent-loop fixes** (Bug #7, Bug #8,
  Bug #11 aggregate message, Functional #30 — commits `5175515`, `729b4eb`), the **cleanup +
  quick-wins batch** (#36, #41, #43–#48 — commit `870f0d0`), the **cancel-during-approval and
  policy batch** (#5, #12, #22, #27, #40, #42 — commit `5b4c14b`) and the **test-gap batch**
  (anyio pin, fuzz, `/load`+`/sessions`, turn bounds — commit `33fa6fd`).
- Offline suite: **664 passed, 10 skipped** (10 skips are the `LOCAL_AGENT_LIVE=1`-gated tests;
  outbound DNS is unavailable in this sandbox, so live-server runs need a networked host).

---

## Status

### Done

| Item | Fix | Commit |
|---|---|---|
| Bug #1 — `ComposeResult` import | added `from textual.app import ComposeResult` | `8c4095c` |
| Bug #2 — `tool_call_id` persistence | migration 3 + read/write in `SessionStore` | `8c4095c` |
| Bug #3 — agent-mode reload rendering | tool msgs → `ToolActivityMsg`, skip blank tool-call bubbles | `8c4095c` |
| Bug #9 / #10 / #38 — orphaned `tool_calls` | `_close_open_tool_calls()` fills synthetic results on stop paths; cancel/failure paths verified not to orphan | `8c4095c` |
| Bug #35 — regen orphans tool msgs | `action_regen` removes the whole last turn, keeps the user msg | `8c4095c` |
| Optimization #8 — `rg` literal `-` / injection | `--` before query + `--no-config` (`--max-count` skipped: already kills at limit) | `1676aca` |
| Security #14 — browser navigation SSRF | `context.route` guard re-validates every `document` navigation via `check_destination` (partial: sub-resources pass through by design) | `21b03bb` |
| Security #18 — sandbox memory limit | `rlimit_as` policy field + `prlimit --as` (partial: other bwrap hardening gaps remain) | `21b03bb` |
| Security #21 — audit log hardening | owner-only `0600` + 5 MiB size cap + bounded rotation (`.1`–`.5`); writes stay best-effort | `289b9a1` |
| Security #25 — skills-root workspace guard | `validate_config` warns when a skill root resolves inside a workspace root (skill-injection risk) | `289b9a1` |
| Security #17 — atomic-write symlink guard | `lstat` before `os.replace` refuses a symlink target; hardlinks safe by design (documented) | `289b9a1` |
| Bug #7 — SSE stop latency | `stop_event` raced against chunk arrival (no waiting for the next SSE line) | `5175515` |
| Bug #8 — `finish_reason == "length"` | truncation reported as `"output limit reached: the response was truncated..."` instead of a bare protocol error | `5175515` |
| Optimization #10 / #11 — SSE + pool | `Accept: text/event-stream` + `stream_options.include_usage`; `httpx.Limits(max_connections=2)` | `5175515` |
| Bug #11 — aggregate-limit message | failure message carries the partial-output counts, not just the limit | `729b4eb` |
| Functional #30 — central output cap | `_cap_tool_results` enforces `max_tool_output_chars` for every tool in `execute_tool_calls` | `729b4eb` |
| Security #20 — approval binds to file state | `state_fingerprint` hook on write/edit/patch tools; mismatch after approval → audited DENY (`state_changed`) | `86cb3ff` |
| Functional #31 — compaction counts overhead | system prompt + tool-schema chars + marker tokens reserved from the budget before compaction | `fdb20c9` |
| Functional #41 — `bchat.py` dead code | moved to `legacy/` with a baseline docstring; UI title/export prefix renamed to `local-agent` | `870f0d0` |
| Functional #43 — command-session stubs | removed (reported success without delivering input); reimplement on `supervise_process` if needed | `870f0d0` |
| Functional #46 / #45 — sandbox config read | `[sandbox].enabled = false` disables the terminal tool (fail-closed, never host exec); notice severity from `require_bwrap`; `validate_config` warns on missing skill root + inconsistent sandbox config | `870f0d0` |
| Functional #44 — single sandbox-probe path | startup probe (`Services.sandbox_check`) is the runtime source of truth; tool cache is headless-only fallback | `870f0d0` |
| Functional #47 — shared-config mutation | `_agent_config` returns `dataclasses.replace(...)` instead of mutating | `870f0d0` |
| Functional #48 — workspace env override | `LOCAL_AGENT_WORKSPACE`; **env overrides now applied last** so they win over every file layer (real bug found by the new test) | `870f0d0` |
| Functional #36 — `/load` + `/new` during run | notify `Still generating. Esc to stop.` (consistent with `/submit`) | `870f0d0` |
| Bug #5 / Functional #40 — cancel during approval | cancelling mid-tool-batch (incl. pending approval) closes the group with synthetic cancelled results; Esc/Ctrl+Q paths tested | `5b4c14b` |
| Security #12 — http method risk | non-idempotent methods (POST/PUT/PATCH/DELETE) classify high; GET/HEAD stay medium | `5b4c14b` |
| Security #22 — embedded-secret scrubbing | credential shapes (`sk-`, `ghp_`/`github_pat_`, `AKIA`, `xox*`, `Bearer`, key=value secrets) scrubbed from string values before truncation | `5b4c14b` |
| Functional #27 — `ask_before_commands` wired | honored for command-like high-risk actions; escalation deny still wins; browser unaffected | `5b4c14b` |
| Cleanup #42 — `ToolRegistryError.error_code` | unread class attribute removed | `5b4c14b` |
| Test gaps — anyio pin, fuzz, `/load`+`/sessions`, turn bounds | `anyio_backend` pinned to asyncio; seeded fuzz for `_parse_patch` + `validate_tool_arguments`; UI `/load`/`/sessions` with tool messages; cross-turn structural bounds test | `33fa6fd` |

Tests added alongside: orphaned-`tool_calls` stop/limit cases, `tool_call_id` round-trip + provider
coherence, reload-with-tool-messages UI test, regen-whole-turn UI test, `rg` leading-`-` query,
sandbox memory-limit argv, browser navigation-guard decision logic, audit-log `0600` + rotation,
skills-root overlap (in/out of workspace), atomic-write symlink refusal, approval-vs-file-state
drift (unit + loop), compaction fixed-overhead reservation (3), truncation message, SSE stop race,
bounded pool limits, aggregate-limit counts, central output cap, cancel-during-approval (loop +
Esc + Ctrl+Q UI), http-method risk, `ask_before_commands` policy matrix, embedded-secret scrubbing,
registry cleanup, env-override precedence, `/load`+`/new` during run, sandbox-disabled denial,
skill-root warning, anyio pin, fuzz (`_parse_patch`, `validate_tool_arguments`), `/load`+`/sessions`
with tool messages, cross-turn run-state bounds.

### Rejected (false positives — recorded in commit messages)

- **Bug #4** — `_finish_agent_turn` rollback is **not** a bug: it deletes only messages appended
  after the user prompt (`pre_count` captured after append) and restores the user's prompt. The
  "tools already wrote files" concern is a separate side-effect question, not a rollback defect.
- **Bug #6** — `DEFAULT_BASE_URL = "http://127.0.0.1:800"` is **not** a typo for `8080`: it matches
  `tests/integration/test_basalt_live.py` and `README.md`. Only legacy `bchat.py` uses `8080`.

### Remaining (suggested-order next steps)

All items that can be fixed without a design discussion are done. What remains needs a focused
design decision first (see "Arguments & decisions" → tiering):

- **Ripple-effect:** #18 remainder (bwrap `--new-session`, `--cap-drop ALL`, `--unshare-cgroup`,
  seccomp; silent `prlimit` skip, `rlimit_fsize is None`).
- **Untrusted-content design:** #23 (wrap tool output in injection-proof delimiters), #24 (move
  notes/skills out of the `system` role into labelled untrusted context).
- **Architectural:** #13 (SSRF DNS-rebinding → custom `httpx` transport pinning IP + SNI),
  #15 (Chromium under bwrap), #19 (`workspace-network` egress control).
- **Deferred by decision:** #28 (session-scoped approval grants — per-action-only is deliberate),
  #29 (approval countdown display), #32 (token-estimate calibration via `/tokenize`), #33
  (`ctx_total` from the model's real context length), #34 (model-connect retry/backoff), #37
  (parallel tool execution — parallel-safe low-risk only, by design), #39 (streaming tool-call
  args display), #49 (non-text tool content).
- **Housekeeping:** regenerate the stale `local_agent_all_in_one.py` review copy from the tree.

### Remaining (ungrouped)

- **Security:** #13 (documented, unmitigated), #15, #16 (low priority, single-user threat model),
  #18 remainder, #19, #23, #24.
- **Functional:** #26 (memory search-for-model — spec says user-only writes), #28, #29, #32,
  #33, #34, #37, #39, #49.
- **Optimizations:** #1–#7, #9 (not worth it without profiling evidence; RAM-first design already
  bounds the hot paths).
- **Test gaps:** none outstanding except the browser subresource policy (#14 — no browser engine
  installed; decision logic is unit-tested, real `page.route` wiring is not claimed tested per
  spec §17 rule 18).

---

## Arguments & decisions

Rationale and trade-offs behind the work so far, so future sessions can rebuild the reasoning
without re-deriving it.

### Triage of the security gaps (#12–#25)

Sorted into four tiers by cost/risk before any code was touched:

1. **Quick wins** — small, self-contained, no behaviour ripple: **#21** (audit log), **#25**
   (skills roots), **#17** (atomic-write symlink guard). **Done** in `289b9a1`.
2. **Ripple-effect** — change an existing flow, need care + tests: **#12** (treat `http_request`
   POST as high risk → approval flow), **#22** (regex secret scrubbing — false-positive risk on
   file content), **#18 remainder** (bwrap `--new-session`, `--cap-drop ALL`, `--unshare-cgroup`,
   seccomp; silent `prlimit` skip, `rlimit_fsize is None`).
3. **Untrusted-content design** — defence-in-depth changes to how untrusted text reaches the model:
   **#23** (wrap tool output in injection-proof delimiters), **#24** (move notes/skills out of the
   `system` role into clearly-labelled untrusted context).
4. **Architectural** — substantial, need a focused design discussion before coding: **#13**
   (SSRF DNS-rebinding → custom `httpx` transport pinning IP + SNI), **#15** (run Chromium under
   bwrap — the `"browser"` profile is currently dead code), **#19** (`workspace-network` egress
   control).

### Quick-win rationale & trade-offs

- **#21 audit log.** Chose `os.open(..., 0o600)` + explicit `chmod` over `open()` + `chmod` so the
  file is created owner-only with no world-readable window, and the `chmod` also repairs a
  pre-existing looser log and defeats an unusual umask. Size cap + bounded rotation (5 backups)
  instead of unbounded growth; a single record may overshoot the cap by one line, which is
  acceptable. Rotation/write failures are swallowed so auditing can never break the loop.
- **#25 skills roots.** A **warning**, not an error: an intentional nested layout (skills kept in
  the workspace on purpose) should not hard-fail config loading. Paths are `.resolve()`d before the
  containment check so a symlink cannot smuggle a root into the workspace. Only flags roots inside
  `[workspace].allowed_roots`, the agent-writable region.
- **#17 atomic write.** The symlink check is **defense in depth**, not the primary defence: every
  caller resolves the target first, so the guard only trips on a post-resolution swap (best-effort
  check-then-replace). Hardlinks are deliberately **not** checked — `os.replace` swaps the directory
  entry, so the shared inode and all other hardlinks are untouched; adding a hardlink check would be
  wrong (it would refuse legitimate writes).

### Steps 5–7 and batch decisions

- **#20 approval-vs-file-state.** Added an optional `state_fingerprint` hook to the tool protocol;
  write/edit/patch tools hash the resolved target (streaming SHA-256 → 16 hex chars, with
  `"absent"`/`"unreadable"` markers). The loop captures the fingerprint at preview time, re-checks
  after approval, and on mismatch audits a DENY (`state_changed`) and fails the call. A fingerprint
  hook is opt-in per tool, so read-only tools pay nothing.
- **#31 compaction overhead.** `build_model_messages` now takes `tool_specs_chars` and reserves
  system-prompt tokens + tool-schema chars + marker tokens from the budget before compacting; when
  fixed overhead alone exceeds the budget it keeps the most recent window (`MIN_RECENT_MESSAGES`).
  Summarize-then-drop was deferred: a bounded recent window beats an unbounded prompt, and
  summarization needs a second model call design (recorded as follow-up in the docstring).
- **#43 command-session stubs deleted, not fixed.** They reported success without delivering input
  to any live shell — misleading by design. Spec §6.7 lists them as optional; reimplement on
  `supervise_process` when the feature is actually needed.
- **#46 `[sandbox].enabled = false` disables the terminal tool** — fail-closed, never host
  execution; paired with a #45 config warning so the combination isn't silently useless. The
  startup sandbox probe is the single runtime source of truth (#44); the tool's module cache stays
  only as a headless fallback.
- **#48 env-override precedence — real bug found by the new test.** `LOCAL_AGENT_WORKSPACE` (and
  every `LOCAL_AGENT_*` override) was applied **before** the typed TOML sections, so
  `config/settings.toml` overwrote the env values. `load_config` now applies env overrides **last**;
  documented precedence: env > project file > user file > defaults.
- **#22 secret scrubbing is fail-safe.** Over-redaction is acceptable (a scrubbed false positive is
  a cosmetic audit-log loss); under-redaction is the actual risk. Scrubbing runs in
  `_normalize_arguments` **before** truncation so a secret split across the truncation boundary
  can't survive.
- **#27 `ask_before_commands` via name heuristics.** `PermissionPolicy` has no tool-category
  metadata, so `_looks_like_command` matches command-like tool names (markers: `command`, `shell`,
  `terminal`). The privilege-escalation deny still wins over any allow; browser high-risk still
  asks. Symmetric with the existing `ask_before_workspace_writes` handling.
- **Cancel-during-approval (#5/#40).** `_run_turn` wraps `execute_tool_calls` so a
  `CancelledError` mid-batch closes the assistant's `tool_calls` with synthetic cancelled results
  before re-raising — the session never keeps orphaned tool calls. Tested at three levels: loop
  (task cancel while approval pending), UI Esc (prompt dismissed, session coherent), UI Ctrl+Q
  (clean exit; `cleanup()` resolves the pending approval as denial).
- **Test gaps.** `anyio_backend` pinned to asyncio in `tests/conftest.py` (anyio's default fixture
  parameterizes over every installed backend; the harness is asyncio-only). Fuzz uses stdlib
  `random` with fixed seeds because hypothesis is not installable offline. The cross-turn leak test
  is **structural** (`_ACTIVE_RUNS` empty, no task accumulation, history grows by exactly the
  scripted amount) because raw RSS assertions are flaky on shared runners. The strict validator's
  reject-unknown-fields-at-every-depth behaviour for nested objects without a nested schema is
  documented by a fuzz test, not changed.

### Rejected review items (false positives)

- **#4** — the `_finish_agent_turn` rollback is correct: `pre_count` is captured **after** the user
  message is appended, so rollback deletes only post-prompt messages and restores the user prompt.
  "Tools already wrote files" is a side-effect concern, not a rollback defect.
- **#6** — `DEFAULT_BASE_URL = "http://127.0.0.1:800"` is not a typo for `8080`; it matches
  `tests/integration/test_basalt_live.py` and `README.md`. Only legacy `bchat.py` uses `8080`.

### Standing design constraints (from the spec / accepted decisions)

- Sandbox argv stays a **list** (no host shell, no string concatenation); sandbox tools **fail
  closed** with no host-exec fallback. Network tools fail closed like `run_command`/`bwrap`.
- `[tools].http` / `[tools].browser` default **false**; browser is lazy + fail-closed
  (`browser_unavailable`), mirroring the `bwrap` precedent.
- Skills never execute code, grant tools, or change policy; skill text is labelled untrusted;
  disabled manifests don't consume auto-select slots. Memory snippets are untrusted context, never
  policy.
- RAM-first: stream + truncate early, bounded pools, lazy browser worker, nothing lingers between
  turns. Deviations from spec signatures are documented (README + HANDOVER).
- **Spec §15:** do not claim unmeasured targets. **§17 rule 18:** never claim a security property is
  tested without an explicit test — e.g. the browser navigation guard's real `page.route` wiring is
  NOT claimed tested (no browser engine installed; only decision logic is unit-tested).

---

## Review (verbatim)

### Bugs (will break at runtime)

1. **`ui/messages.py` missing `ComposeResult` import.** `compose()` is annotated with it, and `from __future__ import annotations` hides this at import time, but it's still a lint failure. Fix: `from textual.app import ComposeResult`.
2. **`SessionStore.load_session` drops `tool_call_id`.** It hardcodes `tool_call_id=None` and `save_message` never persists it. After reload, tool messages lose their ID, so provider requests with tool history break (the API rejects orphaned tool messages). Fix: add a `tool_call_id` column (migration 3) and read and write it, or store it in `metadata_json` and restore it.
3. **Agent-mode reload renders badly.** `_render_session` skips `tool` messages and shows empty-content assistant tool-call messages as blank bubbles. Fix: render tool messages as `ToolActivityMsg`, and skip assistant messages with no content and only tool_calls.
4. **`_finish_agent_turn` rollback only partly works.** If the turn fails after tool calls and there's no answer, you delete messages and the user prompt. But tools may have already written files, so the rollback hides real side effects. Fix: only roll back when `tool_calls == 0`.
5. **Ctrl+Q/quit during a pending approval.** `cleanup` resolves futures, but `handle_approval_request` awaits `future` inside a loop that can be cancelled. Mostly fine, but test it.
6. **`DEFAULT_BASE_URL = "http://127.0.0.1:800"`** is likely a typo for `8080`. The bchat baseline used 8080 and the test docs mention 8080 too.
7. **`stream_chat_completion` stop handling.** It only checks `stop_event` after a chunk arrives, so a stalled stream won't stop until the next SSE line. Fix: race `aiter_lines().__anext__()` against `stop_event.wait()`.
8. **No `finish_reason == "length"` handling.** A truncated tool call JSON becomes a `ModelProtocolError` with no hint. Fix: detect `length` and report "output limit reached".
9. **The `max_tool_calls` check ignores the current step's partial progress**, and `max_steps` is checked after the assistant message is appended. On stop, you leave an assistant message with unanswered `tool_calls` in the session. That orphaned history breaks the next turn. Fix: on STOP, append synthetic tool results for each call, or pop the assistant message.
10. **Same orphan problem on cancel/failure mid-batch** (repeat-limit stop, aggregate limit, cancel). Fix: a helper `close_open_tool_calls(session)` that fills in "cancelled/skipped" tool results.
11. **`aggregate_chars` check runs after results are appended but the loop continues only if under the limit.** The failure message gives the user no partial answer. Minor.

### Security gaps

12. **`classify_tool_action` raises risk by name only.** `http_request` comes back "medium" from the classifier, but its POST can exfiltrate data. Consider treating POST as high.
13. **SSRF DNS-rebinding TOCTOU is acknowledged but unmitigated.** Fix: pin the resolved IP via a custom `httpx` transport (connect to the IP, set the `Host` header and SNI).
14. **Browser tool has no network policy for subresources and redirects.** Only the initial URL is checked, so the page can load `http://127.0.0.1` via JS, iframes or redirects. Fix: use Playwright `context.route("**/*")` to validate every request through `check_destination`, and block downloads and `file:`.
15. **Browser runs unsandboxed on the host.** The "browser" bwrap profile exists but isn't used. Fix: launch Chromium under `build_bwrap_argv`, or at least a fresh temp profile and `--disable-extensions`.
16. **`resolve_authorized_path` TOCTOU.** There's a check-then-use gap for symlink swaps. Fix: `os.open` with `O_NOFOLLOW` and `openat`-style validation. Low priority given the single-user threat model.
17. **`atomic_write_text` on a symlink target.** `os.replace` replaces the symlink itself. It's resolved beforehand, so it's OK, but there's no check for hardlinks.
18. **Bwrap profile gaps.**
    - No `--new-session` (TIOCSTI escape).
    - No `--cap-drop ALL`.
    - No `--unshare-cgroup`.
    - No seccomp filter.
    - `prlimit` is skipped silently when missing.
    - `rlimit_fsize` is None.
    - No memory limit (`--as`), so a command can OOM the host. Fix: add `--as` or a cgroup/`systemd-run --scope -p MemoryMax`.
19. **`workspace-network` profile gives full host network** (the code admits this). Needs an egress proxy or a netns plus nftables.
20. **Approval binds to arguments but not to the file state.** The diff preview is computed before the user approves, and the file can change before the write. Fix: hash the old content at preview time and verify it in `execute`.
21. **Audit log has no rotation, permissions (0600) or size cap.** Fix: set `chmod 600`, add rotation.
22. **Secret redaction is key-based only.** Secrets inside `command` strings or file content aren't caught. Consider regex scrubbing for common key patterns.
23. **Prompt-injection defenses are label-only.** Tool output (web pages, files) goes into the context as plain `tool` role. Fix: wrap it in delimiters and strip or escape the markers.
24. **Notes and skill text are injected into the system role.** That gives untrusted content the highest authority despite the labels. Fix: inject notes as a user-role or tool-role "context" message.
25. **`skills` roots include `./skills`** (CWD-relative via `_expand`, which resolves to PROJECT_ROOT). Fine, but a malicious repo dropped in the workspace can't add skills. Verify roots never fall under the workspace.

### Functional gaps

26. **`memory` group isn't an actual tool.** The `memory` ToolsConfig toggle only gates retrieval. That matches the spec (user-only writes), but "search_memory" for the model is absent.
27. **`ask_before_commands` and `ask_before_workspace_writes` are partly ignored.** `ask_before_commands` is never read in `evaluate_permission`, so high risk always asks. `allow_workspace_reads=False` only affects low risk. Wire them up or remove them.
28. **No "always allow this session" option** in the approval UI. That causes approval fatigue, and per-action only is a strict choice. Consider scoped session grants (tool + path prefix).
29. **Approval timeout (120s) can fire while the user is scrolling.** There's no countdown display. Fix: show remaining time.
30. **No tool-result truncation for the model in read_file/list/search**, aside from their own limits. `max_tool_output_chars` is only applied by terminal and http. Fix: enforce it centrally in `execute_tool_calls`.
31. **Context compaction is just dropping old messages.** No summarization, and the system prompt, skills and notes aren't counted in the budget. Tool schemas aren't counted either. Fix: count `system_prompt` plus the `specs` JSON, and add a summarize-then-drop step.
32. **Token estimate is chars/4.** Inaccurate for code and CJK. Fix: use the server's `/tokenize` endpoint, or calibrate from `usage.prompt_tokens`.
33. **`ctx_total` in the UI uses `app.max_context_tokens`, not the model's real context length.**
34. **No retry/backoff on model connect errors** (only the UI probe).
35. **Thinking/reasoning content is stored but not replayed**, which is fine. But on retry (Ctrl+R) in agent mode, `action_regen` pops only the last assistant message, leaving tool messages orphaned. Fix: pop back to the last user message.
36. **`/load` and `/new` during an approval or run** aren't blocked consistently (`/load` doesn't check `generating`, though submit does block).
37. **Parallel tool execution with a shared approval UI.** Only parallel-safe low-risk tools run in parallel, so it's OK.
38. **`ModelUnavailable` mid-agent-turn** leaves a partial session with no cleanup (see #9).
39. **Streaming tool-call UI.** There's no display of tool-call args as they stream, so the user sees nothing until the step finishes.
40. **No `/cancel` for a pending approval via Esc.** Esc sets `_stop`, and the approval wait watches `cancel_event`, so this works. Verify the prompt widget disappears.
41. **`bchat.py` is dead code.** Delete it or move it to `legacy/`.
42. **`ToolRegistryError.error_code`** is set as a class attribute that nothing reads. Minor cleanup.
43. **`close_all_sessions`/command sessions** are stubs that return "accepted" but deliver nothing. Remove or implement them, because stub success is misleading.
44. **`_sandbox_check` caching** is never invalidated, and the app also probes at startup, so you have two code paths. Use `Services.sandbox_check` only.
45. **`validate_config` doesn't check** `skills.roots` existence, `tools.terminal` versus `sandbox.enabled` consistency, or `sandbox.enabled=False` (which is ignored by the terminal tool).
46. **`sandbox.require_bwrap` and `sandbox.enabled` are never read.**
47. **`agent.enabled_tools` mutation.** `_agent_config` mutates the shared config object. Fix: copy it with `dataclasses.replace`.
48. **Env override for `workspace`** has no `LOCAL_AGENT_WORKSPACE`.
49. **Non-text tool content** (images, PDFs) isn't supported. That's fine for now.

### Test gaps

- No test that **orphaned tool_calls** are handled after a stop, cancel or limit.
- No test for **session reload with tool messages** (`tool_call_id` loss, #2).
- No test for the **browser subresource policy** (#14).
- No test of **approval vs. file-state drift** (#20).
- The **`anyio` marker** needs `anyio_backend` pinned to asyncio, because trio would fail. Add a conftest fixture.
- No **fuzz/property tests** for `_parse_patch` and `validate_tool_arguments`.
- No **UI test for `/load`/`/sessions` with tool messages.**
- No **memory-leak/RSS test** across multiple turns.

### Optimizations

1. `build_model_messages` and `estimate_message_tokens` recompute `len(content)` on every step. Cache a per-message token count in `metadata`.
2. `_find_note` loads 200 notes just for prefix matching. Use `WHERE id LIKE ?||'%' LIMIT 2`.
3. `list_sessions` uses `LEFT JOIN … GROUP BY`. Maintain a `message_count` column, or index `messages(session_id)` (already present).
4. `save_message` runs 2 to 3 queries per message. Batch the persistence of a turn's messages in one transaction.
5. `tick()` at 0.12s re-renders Markdown on every length change. Throttle the Markdown update to about 5 to 8 Hz, and `Markdown.update` for long answers is O(n) each time. Use Textual's `MarkdownStream` if available.
6. `discover_skills` re-scans and re-parses on every turn (and again in `load_skill` per name). Cache by root mtime.
7. `default_registry()` is rebuilt every turn. Build it once per app.
8. `SearchFilesTool` with rg lacks `--no-config` and `--max-count`. Add them, and add `--` before the query so a leading `-` can't become a flag. Right now `query="-e foo"` is passed positionally, so this is also a minor injection bug.
9. `list_directory` recursive does `is_dir()` and `stat()` per entry. Use `os.scandir` entries.
10. `iter_sse_payloads` creates a new `json.loads` per line, which is fine. Add `Accept: text/event-stream` and `stream_options: {"include_usage": true}` to the payload so usage arrives reliably.
11. Use `httpx` HTTP/1.1 keep-alive on the model client (already pooled). Set `Limits(max_connections=2)`.

### Suggested order

1. Fix orphaned tool calls (#9, #10, #35).
2. Fix `tool_call_id` persistence and reload rendering (#2, #3).
3. Fix the `rg` argument bug and the 8080 default.
4. Add the browser request routing and the sandbox memory limit (#14, #18).
5. Check file state at approval (#20) and enforce output caps centrally (#30).
6. Count the full prompt in compaction (#31).
7. Clean up dead code and unread config (#41, #43, #46).