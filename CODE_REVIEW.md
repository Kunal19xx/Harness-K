# local-agent — code review backlog

Prioritized review of the `local-agent` harness, submitted in-session and saved here as the
working backlog. **The review body below is verbatim.** A short status header is prepended for
tracking; per-item work is verified against source before editing (spec §17 rule 18: never claim
a security property is tested without an explicit test).

Note: the **Optimizations** list restarts numbering at `#1`, so "Optimization #8" (the `rg`
argument bug) is distinct from "Bug #8" (`finish_reason == "length"`). Items are cross-referenced
by category below to avoid collisions.

- Saved: 2026-12-18
- Progress so far: suggested-order **steps 1–4 complete** (commits `8c4095c`, `1676aca`, `21b03bb`)
  plus the **security quick wins** (#17, #21, #25 — commit `289b9a1`).
- Offline suite: **515 passed, 10 skipped** (10 skips are the `LOCAL_AGENT_LIVE=1`-gated tests).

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

Tests added alongside: orphaned-`tool_calls` stop/limit cases, `tool_call_id` round-trip + provider
coherence, reload-with-tool-messages UI test, regen-whole-turn UI test, `rg` leading-`-` query,
sandbox memory-limit argv, browser navigation-guard decision logic, audit-log `0600` + rotation,
skills-root overlap (in/out of workspace), atomic-write symlink refusal.

### Rejected (false positives — recorded in commit messages)

- **Bug #4** — `_finish_agent_turn` rollback is **not** a bug: it deletes only messages appended
  after the user prompt (`pre_count` captured after append) and restores the user's prompt. The
  "tools already wrote files" concern is a separate side-effect question, not a rollback defect.
- **Bug #6** — `DEFAULT_BASE_URL = "http://127.0.0.1:800"` is **not** a typo for `8080`: it matches
  `tests/integration/test_basalt_live.py` and `README.md`. Only legacy `bchat.py` uses `8080`.

### Remaining (suggested-order next steps)

- **Step 5** — Security #20 (approval binds to args, not file state / TOCTOU), Functional #30
  (central `max_tool_output_chars` enforcement in `execute_tool_calls`).
- **Step 6** — Functional #31 (compaction must count system prompt + skills + notes + tool schemas).
- **Step 7** — cleanup: Functional #41 (`bchat.py` dead code), #43 (stub command sessions),
  #46 (`sandbox.require_bwrap` / `sandbox.enabled` never read).

### Remaining (ungrouped)

- **Bugs:** #5 (Ctrl+Q during approval — test it), #7 (stream stop latency), **#8
  (`finish_reason == "length"` — confirmed real, not yet fixed)**, #11 (aggregate-chars message).
- **Security:** #12, #13 (documented, unmitigated), #15, #16, #19, #22, #23, #24.
- **Functional:** #26–#29, #32, #33, #34, #36–#40, #42, #44, #45, #47–#49.
- **Test gaps:** approval-vs-file-state drift (#20), `anyio_backend` pinned to asyncio, fuzz/property
  tests for `_parse_patch` / `validate_tool_arguments`, UI `/load`+`/sessions` with tool messages,
  memory-leak/RSS test across turns.
- **Optimizations:** #1–#7, #9–#11.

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