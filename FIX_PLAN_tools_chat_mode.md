# Fix plan — `/tools` must not imply tools are enabled in chat mode

**Idea:** in chat mode the `/tools` command must never suggest that tools are
enabled (and of course must never enable any). Tools exist only in agent mode.

## Problem (verified in code)

- `_enabled_tool_names()` (`ui/chat.py:925`) reads only the `[tools]` config
  gates — it ignores `self.mode`.
- The `/tools` branch (`ui/chat.py:559-561`) prints `Enabled tools: …` with
  that list. With shipped defaults (`config/settings.toml`: `filesystem =
  true`, `terminal = true`) the user in **chat mode** (the default,
  `default_mode = "chat"`) sees:
  `Enabled tools: read_file, list_directory, search_files, write_file,
  edit_file, apply_patch, run_command`
  — while chat mode actually sends **no tools at all** to the model
  (`_run_generation`, `ui/chat.py:1296`, calls `stream_chat_completion`
  without `tools=`; `model/client.py` omits the key when empty).
- The word "Enabled" is therefore wrong in chat mode, and the listing looks
  like a live capability it is not.

**Goal behavior**

| Mode | `/tools` output |
|------|-----------------|
| chat | `Chat mode: no tools are enabled (tools only run in agent mode). Configured for agent mode: read_file, …` — or `…: none` if the config gates are all off. **Read-only; changes nothing.** |
| agent | unchanged: `Enabled tools: …` (reflects `[tools]` gates + sandbox availability rules). |

Hard invariant kept: **`/tools` never mutates config or mode in any mode.**

---

## Step 1 — UI fix (`ui/chat.py`)

1. Rename the existing method body to a pure config helper:

   ```python
   def _configured_tool_names(self) -> list[str]:
       """Tool names permitted by the [tools] config gates (mode-independent)."""
       # ... exact current body, unchanged ...
   ```

2. Make `_enabled_tool_names()` mode-aware (thin wrapper):

   ```python
   def _enabled_tool_names(self) -> list[str]:
       """Tools actually enabled for this run.

       Tools only exist in agent mode; chat mode always sends no tools.
       """
       if self.mode != "agent":
           return []
       return self._configured_tool_names()
   ```

   Call-site audit (all three are agent-path-only, so behavior there is
   identical): `/tools` branch (line 560), `_agent_config()` (line 1064),
   permission policy in `_run_agent_generation` (line 1100). The chat-mode
   generation path (`_run_generation`) never consults tool names.

3. Rewrite the `/tools` branch (lines 559-561) to be mode-aware:

   ```python
   elif cmd == "tools":
       if self.mode == "agent":
           names = self._enabled_tool_names()
           await self.say("Enabled tools: " + (", ".join(names) if names else "none"))
       else:
           configured = self._configured_tool_names()
           if configured:
               await self.say(
                   "Chat mode: no tools are enabled (tools only run in agent "
                   "mode). Configured for agent mode: " + ", ".join(configured)
               )
           else:
               await self.say(
                   "Chat mode: no tools are enabled (tools only run in agent "
                   "mode; none configured either)."
               )
   ```

4. `/help` docstring (line 51): keep `/tools` listed but the README row
   wording carries the caveat (Step 2). No help-text change strictly needed;
   optional: leave as-is to avoid churn.

## Step 2 — Docs

- **`README.md:325`** — change the command-table row to:

  ```
  | `/tools` | list tools; tools only run in agent mode (chat mode lists them as agent-configured) |
  ```

- **`HANDOVER.md`** — add a short subsection (e.g. under a new "§8 /tools
  mode-awareness fix" or into the existing conventions/notes area) recording
  the change and the invariant: *"/tools never enables tools; in chat mode it
  never reports them as enabled."*

## Step 3 — Tests + verification

In **`tests/integration/test_ui_smoke.py`**:

1. **New** `test_tools_command_in_chat_mode_reports_no_enabled_tools`:
   default mode is chat with `[tools]` gates on (shipped defaults) →
   `/tools` output contains `no tools are enabled`, and the configured
   names (`read_file`, `run_command`) appear only after the
   "Configured for agent mode" caveat. Then `/agent` → `/tools` → output
   contains `Enabled tools:` with `read_file` and `run_command`. Then
   `/chat` → `/tools` → back to the chat-mode wording.
2. **Extend** `test_tools_command_lists_network_tools_when_enabled`
   (line 778): both apps there never switch to agent mode, so their
   assertions must now go through the chat-mode wording — assert
   `http_request`/`browser_*` appear only in the "Configured for agent
   mode" line when the gates are on, and are absent in chat mode when the
   gates are off.
3. **New** chat-mode-wire assertion: spy on `stream_chat_completion`
   (kwargs capture like `test_temp_and_model_changes_apply_in_agent_mode`),
   send one message in chat mode, assert `"tools" not in kwargs` — proves
   the model request carries no tool schemas regardless of `/tools` output.
4. Run the full offline suite in **one** command (repo convention: big
   batch, not drip-fed):

   ```sh
   .venv/bin/python -m pytest -q
   ```

   Expected: previous count + 2 new tests, 0 regressions
   (baseline before this fix: 55 passed on the touched files; full suite
   last recorded 664 passed / 10 skipped).

5. Regenerate `local_agent_all_in_one.py` from the tree per repo convention
   (generator kept out of repo; raw concatenation) so the executable stays
   in sync — same rule as commits `46b47f0` / `2005429`.

**Commit style:**
`git -c user.name="kunal" -c user.email="kunal@local" commit -m "/tools: mode-aware listing — chat mode never reports tools as enabled"`

---

## Progress log (resume marker — update after every edit)

| # | Task | State |
|---|------|-------|
| 1 | `ui/chat.py` — `_configured_tool_names()` split + mode-aware `_enabled_tool_names()` + mode-aware `/tools` branch | **DONE** (working tree; verified at `ui/chat.py:559-579` and `ui/chat.py:943-953`) |
| 2 | `tests/integration/test_ui_smoke.py` — extend `test_tools_command_lists_network_tools_when_enabled` to the chat-mode wording | **DONE** (both halves now go through the chat-mode wording: `no tools are enabled` caveat + `Configured for agent mode` listing) |
| 3 | New `test_tools_command_in_chat_mode_reports_no_enabled_tools` | **DONE** (chat → `/agent` → `/chat` round trip; asserts read-only: mode + config gates unchanged) |
| 4 | New chat-mode-wire assertion (`"tools" not in kwargs` on `stream_chat_completion`) | **DONE** (`test_chat_mode_request_carries_no_tools`) |
| 5 | Docs: `README.md` `/tools` row + `HANDOVER.md` note | **DONE** (`README.md:325` row rewritten; new `HANDOVER.md` §8) |
| 6 | Full suite `.venv/bin/python -m pytest -q` | **DONE** — **813 passed, 10 skipped, 0 failed** (the 10 skips are opt-in live tests; `test_ui_smoke.py` 29 → 31 tests, +2 new; the 3 touched/new tests pass in isolation) |
| 7 | Regenerate `local_agent_all_in_one.py` | **DONE** (generator kept in `/tmp`, out of repo; verified: all 82 sections byte-identical to the tree, 16 sections changed vs the `8b8a58f` sync = exactly the files modified since) |
| 8 | Commit | **DONE** — `/tools` change committed with the planned message; all-in-one regen committed separately per repo convention (`46b47f0` / `2005429` style). Unrelated working-tree work (`model/streaming.py`, `ui/messages.py`) left uncommitted as instructed — note the regen commit's concatenated copy necessarily reflects the tree as it stands. |

**Unrelated uncommitted work in the tree (keep it, it is not this plan):**
`model/streaming.py` cancels a pending `__anext__` fetch in a `finally` block
(no "Task exception was never retrieved" when the consumer abandons the
generator), and `ui/messages.py` `AssistantMsg.render_now()` returns early
when the bubble is not mounted yet.

**Call-site audit (verified by reading the tree):** `_enabled_tool_names()` is
consulted only at `ui/chat.py:561` (`/tools`, agent branch), `ui/chat.py:1092`
(`_agent_config`) and `ui/chat.py:1128` (permission policy in
`_run_agent_generation`) — all agent-path-only, so the new mode gate cannot
change agent behavior.  `tests/integration/test_ui_smoke.py:494` and `:571`
also call it, both *after* `/agent`, so they stay green.

---

## Out of scope (deliberate)

- `/tools` becoming an *enabler* (toggling gates from chat mode) — the idea
  is the opposite: `/tools` must not enable tools in chat mode. It stays
  read-only in both modes.
- Changing `[tools]` config defaults — gates stay as shipped.