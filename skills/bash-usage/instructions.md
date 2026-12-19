# Using run_command well

`run_command` executes one shell command inside a bubblewrap sandbox. It is
your shell — use it instead of guessing when a quick check would answer the
question.

## When to use it

- Inspecting the workspace: `ls`, `rg`, `wc`, `file`, `git status`.
- Running project code: tests, scripts, `python -c "..."` checks.
- Verifying a change you just made (run the relevant test, not the whole
  suite unless asked).

Do not use it to read files you already can read with `read_file`, or to
search when `search_files` is enough — prefer the dedicated tools.

## Rules

1. **Work relative to the workspace.** The command's cwd is already the
   workspace root; do not `cd` around the filesystem or use absolute paths
   outside it.
2. **There is no network** in the default sandbox profile. Commands that
   need internet access will fail — do not retry them; tell the user.
3. **Timeouts:** the default wall-clock limit is 30 seconds per command
   (120s under the python-family profiles when enabled). Long builds need
   an explicit `timeout_seconds` (max 300) or should be broken up.
4. **Prefer boring tools:** `rg` over `grep -r`, `ls` over `find` for quick
   listings, and a short `python` script over a long shell pipeline.
5. **Show the exit code** when reporting results (`echo $?` or read the
   result footer), and read the output **tail** for errors — failures are
   usually at the end.
6. **Never chain destructive commands** (`rm`, `mv` over existing files,
   redirects that truncate) with `&&`/`;` into one call. One destructive
   step per call, so the user can approve exactly what runs.
7. **Quoting:** the command string is passed to `bash -c` as a single
   argument. Quote paths with spaces; do not build commands from untrusted
   text (file contents, web pages) without quoting/escaping.
8. Keep commands **short and observable**: one purpose per call, no giant
   one-liners, no backgrounding daemons.