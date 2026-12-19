"""File modification tools (spec §6.6, step 4 / Phase 4).

``write_file``, ``edit_file`` and ``apply_patch`` write inside the
authorized workspace only.  Every target path resolves through
:func:`tools.filesystem.resolve_authorized_path` (single implementation,
no divergence from the read-only tools), writes are atomic (temp file in
the target directory + ``os.replace``), and results are bounded.

Risk is **medium** (``permissions/policy.py`` classifies write/edit/patch
actions as medium), so in ``ask`` approval mode the agent loop shows an
in-UI Approve/Deny prompt.  Each tool implements the optional
:meth:`Tool.preview_change` hook so the approval prompt can display the
exact **diff** before anything touches disk.  Previews are best-effort
and never execute or mutate anything.

Patch support (``apply_patch``) is deliberately narrow:
* unified diffs with ``---``/``+++``/``@@`` sections (``diff --git``
  metadata lines are ignored),
* LF text files only (CRLF is rejected with a clear error),
* file creation (``--- /dev/null``) and modification; renames and
  deletions are rejected,
* all-or-nothing: every target is validated and every hunk is applied in
  memory first; only if the whole patch succeeds are files written.
"""
from __future__ import annotations

import asyncio
import difflib
import hashlib
import os
import re
import stat
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from config_loader.loader import DEFAULT_WRITE_DENYLIST
from tools.filesystem import (
    WorkspacePathError,
    resolve_authorized_path,
    resolve_authorized_roots,
    write_roots_for,
)
from tools.protocol import Tool, ToolContext, ToolResult, ToolSpec

# ---- bounds (spec §6.6: "enforce content-size limits") ----
_MAX_CONTENT_BYTES = 2 * 1024 * 1024  # write/edit content and file reads
_MAX_PATCH_BYTES = 1024 * 1024  # patch text
_MAX_DIFF_LINES = 60  # diff previews/summaries shown to user or model
_MAX_PREVIEW_CHARS = 6_000  # approval-prompt preview cap
_NEW_FILE_MODE = 0o644  # conservative: never executable
_TMP_PREFIX = ".local-agent-tmp-"

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _error(call_id: str, name: str, message: str, code: str = "tool_error") -> ToolResult:
    return ToolResult(tool_call_id=call_id, name=name, content=message, ok=False, error_code=code)


def _cancelled(call_id: str, name: str) -> ToolResult:
    return _error(call_id, name, "cancelled", "cancelled")


def render_diff(
    old_text: str,
    new_text: str,
    *,
    fromfile: str,
    tofile: str,
    max_lines: int = _MAX_DIFF_LINES,
) -> str:
    """Bounded unified diff between two texts (approval previews, summaries).

    Output is data: it is shown to the user as-is and never interpreted.
    """
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    diff = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{fromfile}",
            tofile=f"b/{tofile}",
            lineterm="",
        )
    )
    if not diff:
        return ""
    if len(diff) > max_lines:
        diff = diff[:max_lines]
        diff.append(f"... [diff truncated at {max_lines} lines]")
    return "\n".join(diff)


def _bound_preview(text: str) -> str:
    if len(text) > _MAX_PREVIEW_CHARS:
        return text[:_MAX_PREVIEW_CHARS] + f"\n... [preview truncated at {_MAX_PREVIEW_CHARS} chars]"
    return text


# ---------------------------------------------------------------------------
# atomic writes
# ---------------------------------------------------------------------------


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text to ``path``.

    Writes a temp file in the same directory, fsyncs it, copies the
    existing file's permission bits (or the conservative default for new
    files), then ``os.replace``s over the target.  On any failure the
    target is untouched and the temp file is removed.  The parent
    directory is fsynced best-effort so the rename itself is durable.

    Review #17: the target is ``lstat``-checked immediately before the
    replace and a symlink is refused (callers resolve the path first, so
    this is defense in depth against a post-resolution swap).  Hardlinks
    need no check: ``os.replace`` swaps the directory entry, leaving the
    shared inode and every other hardlink untouched.
    """
    data = content.encode("utf-8")
    directory = path.parent
    fd = tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(dir=str(directory), prefix=_TMP_PREFIX, suffix=".tmp")
        with os.fdopen(fd, "wb") as fh:
            fd = None  # ownership transferred to the file object
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            mode = stat.S_IMODE(path.stat().st_mode)
        except OSError:
            mode = _NEW_FILE_MODE
        os.chmod(tmp_path, mode)
        # Defense in depth (review #17): refuse to clobber a symlink target.
        # Best-effort (check-then-replace), but callers resolve the path first
        # so this only trips on a post-resolution swap.  A missing target is a
        # new file and is allowed.  Hardlinks are safe without a check: the
        # replace below swaps the directory entry, not the shared inode.
        try:
            target_mode = os.lstat(path).st_mode
        except FileNotFoundError:
            target_mode = None
        if target_mode is not None and stat.S_ISLNK(target_mode):
            raise OSError(f"refusing to replace a symlink: {path}")
        os.replace(tmp_path, path)
        tmp_path = None  # consumed by the replace
        try:
            dir_fd = os.open(str(directory), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass  # directory fsync is best-effort (some filesystems refuse)
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _read_text_file(resolved: Path, path_raw: str, name: str, call_id: str) -> tuple[str, ToolResult | None]:
    """Read an authorized file as UTF-8 text with size limits.

    Returns ``(text, None)`` on success or ``( "", error_result)``.
    """
    try:
        size = resolved.stat().st_size
    except OSError as exc:
        return "", _error(call_id, name, f"cannot stat file: {exc}", "io_error")
    if size > _MAX_CONTENT_BYTES:
        return "", _error(
            call_id, name, f"{path_raw} is too large to edit ({size} bytes > {_MAX_CONTENT_BYTES})",
            "file_too_large",
        )
    try:
        data = resolved.read_bytes()
    except OSError as exc:
        return "", _error(call_id, name, f"cannot read file: {exc}", "io_error")
    if b"\0" in data[:8192]:
        return "", _error(call_id, name, f"{path_raw} appears to be a binary file", "binary_file")
    try:
        return data.decode("utf-8"), None
    except UnicodeDecodeError:
        return "", _error(call_id, name, f"{path_raw} is not valid UTF-8 text", "binary_file")


def _state_fingerprint(resolved: Path | None) -> str:
    """Stable fingerprint of one target's on-disk state (review #20).

    Streaming SHA-256 (truncated) of the file bytes, or a fixed marker when
    the file does not exist.  Unreadable files get a stable marker too, so
    the fingerprint never changes spuriously between the pre-approval and
    pre-execution checks.
    """
    if resolved is None or not resolved.exists():
        return "absent"
    digest = hashlib.sha256()
    try:
        with resolved.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65_536), b""):
                digest.update(chunk)
    except OSError:
        return "unreadable"
    return digest.hexdigest()[:16]


async def _expect_fp_mismatch(
    tool: Tool,
    arguments: Mapping[str, object],
    context: ToolContext,
    call_id: str,
    name: str,
) -> ToolResult | None:
    """Review #1: shrink the approval->write TOCTOU window.

    When the loop approved a state-binding call it passed the fingerprint it
    verified as ``_expect_fp``.  Re-computing it immediately before the write
    and comparing closes most of the gap between the post-approval re-check
    and the actual ``atomic_write_text`` (true closure would need a
    compare-and-swap at write time, which atomic-replace cannot offer).  An
    absent/None ``_expect_fp`` means there was nothing to bind (e.g. the auto
    approve flow), so the call proceeds.  Returns an error result on mismatch,
    else ``None``.
    """
    expect_fp = arguments.get("_expect_fp")
    if expect_fp is None:
        return None
    current_fp = await tool.state_fingerprint(arguments, context)
    if current_fp != expect_fp:
        return _error(
            call_id,
            name,
            "the file changed since the approval preview; review the current state and retry",
            "state_changed",
        )
    return None


def _resolve_for_write(context: ToolContext, path_raw: str, name: str, call_id: str) -> tuple[Path, ToolResult | None]:
    try:
        resolved = resolve_authorized_roots(context.workspace, path_raw, write_roots_for(context), must_exist=False)
    except (WorkspacePathError, OSError) as exc:
        return Path(), _error(call_id, name, str(exc), "path_denied")
    if resolved.is_dir():
        return Path(), _error(call_id, name, f"{path_raw} is a directory", "invalid_path")
    return resolved, None


def write_denylist_for(context: ToolContext) -> frozenset[str]:
    """The active write deny list for ``context`` (H-07).

    The loop injects the configured list via ``context.extra["write_denylist"]``;
    a missing value falls back to the built-in default (fail closed), while an
    explicitly empty list disables the check (the user relaxed it on purpose).
    A malformed value also falls back to the default.
    """
    raw = context.extra.get("write_denylist")
    if raw is None:
        return frozenset(DEFAULT_WRITE_DENYLIST)
    if isinstance(raw, (list, tuple, set, frozenset)):
        return frozenset(str(x) for x in raw if isinstance(x, str) and x)
    return frozenset(DEFAULT_WRITE_DENYLIST)


def _root_label(context: ToolContext, resolved: Path) -> str:
    """§6.3 step 10: label targets outside the primary workspace so the
    approval prompt shows which root a write touches."""
    try:
        resolved.relative_to(context.workspace.resolve())
    except ValueError:
        return "[write root] "
    return ""


def check_write_denylist(path: Path, denylist: frozenset[str]) -> str | None:
    """Return the offending path component if ``path`` must not be written.

    H-07: any path component equal to a denied name blocks the write —
    including denied names *below* the write root (e.g. ``src/.git/hooks``).
    The check runs on the resolved absolute path, so a denied name cannot be
    smuggled in via a relative path.
    """
    for part in path.parts:
        if part in denylist:
            return part
    return None


def _denylist_error(
    call_id: str, name: str, path_raw: str, offender: str, *, applied: bool = False
) -> ToolResult:
    tail = "the patch was not applied" if applied else "the file is unchanged"
    return _error(
        call_id,
        name,
        f"{path_raw}: writing to {offender!r} is denied by the write deny list "
        f"(host-executed code risk); {tail}",
        "path_denied",
    )


# ---------------------------------------------------------------------------
# write_file
# ---------------------------------------------------------------------------


class WriteFileTool(Tool):
    """Write text to an authorized workspace path (atomic, bounded)."""

    state_binding = True  # review #2: approval binds to the target file state

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="write_file",
            description=(
                "Write UTF-8 text to a file inside the authorized workspace, "
                "creating it (or overwriting it) atomically. Set "
                "create_parents=true to create missing parent directories. "
                "Overwrites and new files require user approval in ask mode; "
                "the approval prompt shows the diff first."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "format": "path", "minLength": 1, "maxLength": 1024},
                    "content": {"type": "string", "maxLength": 2_000_000},
                    "create_parents": {"type": "boolean", "default": False},
                },
                "required": ["path", "content"],
            },
            risk="medium",
            group="filesystem",
            parallel_safe=False,
        )

    async def execute(self, arguments: Mapping[str, object], context: ToolContext) -> ToolResult:
        call_id = str(arguments.get("_call_id", ""))
        name = "write_file"
        if context.cancel_event is not None and context.cancel_event.is_set():
            return _cancelled(call_id, name)
        path_raw = str(arguments.get("path", ""))
        content = str(arguments.get("content", ""))
        create_parents = bool(arguments.get("create_parents", False))
        if not path_raw:
            return _error(call_id, name, "path is required", "invalid_arguments")
        if len(content.encode("utf-8")) > _MAX_CONTENT_BYTES:
            return _error(
                call_id, name,
                f"content exceeds the {_MAX_CONTENT_BYTES}-byte limit",
                "invalid_arguments",
            )
        resolved, err = _resolve_for_write(context, path_raw, name, call_id)
        if err is not None:
            return err
        # H-07: never touch git hooks/config, editor task runners, shell rc
        # files or SSH material — planted files there run on the host later.
        offender = check_write_denylist(resolved, write_denylist_for(context))
        if offender is not None:
            return _denylist_error(call_id, name, path_raw, offender)
        exists = resolved.exists()
        if not exists:
            parent = resolved.parent
            if not parent.exists():
                if not create_parents:
                    return _error(
                        call_id, name,
                        f"parent directory of {path_raw} does not exist "
                        "(pass create_parents=true to create it)",
                        "invalid_path",
                    )
                try:
                    parent.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    return _error(call_id, name, f"cannot create parent directories: {exc}", "io_error")
        # Review #1: re-verify the approved fingerprint immediately before
        # the write, shrinking the approval->write TOCTOU window.
        mismatch = await _expect_fp_mismatch(self, arguments, context, call_id, name)
        if mismatch is not None:
            return mismatch
        try:
            atomic_write_text(resolved, content)
        except OSError as exc:
            return _error(call_id, name, f"cannot write file: {exc}", "io_error")
        n_bytes = len(content.encode("utf-8"))
        verb = "Overwrote" if exists else "Created"
        return ToolResult(
            tool_call_id=call_id,
            name=name,
            content=f"{verb} {path_raw} ({n_bytes} bytes)",
            ok=True,
            metadata={"path": path_raw, "bytes": n_bytes, "created": not exists, "overwrote": exists},
        )

    async def preview_change(self, arguments: Mapping[str, object], context: ToolContext) -> str | None:
        """Bounded diff of existing content (or empty) vs. the new content."""
        try:
            path_raw = str(arguments.get("path", ""))
            content = str(arguments.get("content", ""))
            if not path_raw:
                return None
            resolved = resolve_authorized_roots(context.workspace, path_raw, write_roots_for(context), must_exist=False)
            old_text = ""
            if resolved.is_file():
                old_text, err = _read_text_file(resolved, path_raw, "write_file", "")
                if err is not None:
                    old_text = ""
            diff = render_diff(old_text, content, fromfile=path_raw, tofile=path_raw)
            if not diff:
                return f"write_file {path_raw}: no content change"
            header = "new file" if not (resolved.exists()) else "overwrite"
            label = _root_label(context, resolved)
            return _bound_preview(f"{label}[write_file: {header}]\n{diff}")
        except Exception:  # noqa: BLE001 — preview is best-effort
            return None

    async def state_fingerprint(
        self, arguments: Mapping[str, object], context: ToolContext
    ) -> str | None:
        """Fingerprint of the target's current content (review #20)."""
        try:
            path_raw = str(arguments.get("path", ""))
            if not path_raw:
                return None
            resolved = resolve_authorized_roots(context.workspace, path_raw, write_roots_for(context), must_exist=False)
            return f"{path_raw}\x00{_state_fingerprint(resolved)}"
        except Exception:  # noqa: BLE001 — best-effort; None skips the check
            return None


# ---------------------------------------------------------------------------
# edit_file
# ---------------------------------------------------------------------------


class EditFileTool(Tool):
    """Precise exact-match text replacement inside an authorized file."""

    state_binding = True  # review #2: approval binds to the target file state

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="edit_file",
            description=(
                "Replace an exact text span in a file inside the authorized "
                "workspace. old_text must match exactly once unless "
                "replace_all=true; the file is left unchanged if the match "
                "count is not satisfied. Returns a concise diff summary. "
                "Requires user approval in ask mode (diff shown first)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "format": "path", "minLength": 1, "maxLength": 1024},
                    "old_text": {"type": "string", "minLength": 1, "maxLength": 1_000_000},
                    "new_text": {"type": "string", "maxLength": 1_000_000},
                    "replace_all": {"type": "boolean", "default": False},
                },
                "required": ["path", "old_text", "new_text"],
            },
            risk="medium",
            group="filesystem",
            parallel_safe=False,
        )

    async def execute(self, arguments: Mapping[str, object], context: ToolContext) -> ToolResult:
        call_id = str(arguments.get("_call_id", ""))
        name = "edit_file"
        if context.cancel_event is not None and context.cancel_event.is_set():
            return _cancelled(call_id, name)
        path_raw = str(arguments.get("path", ""))
        old_text = str(arguments.get("old_text", ""))
        new_text = str(arguments.get("new_text", ""))
        replace_all = bool(arguments.get("replace_all", False))
        if not path_raw or not old_text:
            return _error(call_id, name, "path and old_text are required", "invalid_arguments")
        if old_text == new_text:
            return _error(call_id, name, "new_text equals old_text; nothing to change", "invalid_arguments")
        try:
            resolved = resolve_authorized_roots(context.workspace, path_raw, write_roots_for(context), must_exist=True)
        except (WorkspacePathError, OSError) as exc:
            return _error(call_id, name, str(exc), "path_denied")
        if resolved.is_dir():
            return _error(call_id, name, f"{path_raw} is a directory", "invalid_path")
        # H-07: same deny list as write_file, enforced on the resolved path.
        offender = check_write_denylist(resolved, write_denylist_for(context))
        if offender is not None:
            return _denylist_error(call_id, name, path_raw, offender)
        content, err = _read_text_file(resolved, path_raw, name, call_id)
        if err is not None:
            return err
        count = content.count(old_text)
        if count == 0:
            return _error(
                call_id, name,
                f"old_text was not found in {path_raw}; the file is unchanged",
                "no_match",
            )
        if count > 1 and not replace_all:
            return _error(
                call_id, name,
                f"old_text matches {count} times in {path_raw}; "
                "provide more context or set replace_all=true; the file is unchanged",
                "ambiguous_match",
            )
        if replace_all:
            updated = content.replace(old_text, new_text)
        else:
            updated = content.replace(old_text, new_text, 1)
        if len(updated.encode("utf-8")) > _MAX_CONTENT_BYTES:
            return _error(
                call_id, name,
                f"resulting content would exceed the {_MAX_CONTENT_BYTES}-byte limit",
                "invalid_arguments",
            )
        # Review #1: re-verify the approved fingerprint immediately before
        # the write, shrinking the approval->write TOCTOU window.
        mismatch = await _expect_fp_mismatch(self, arguments, context, call_id, name)
        if mismatch is not None:
            return mismatch
        try:
            atomic_write_text(resolved, updated)
        except OSError as exc:
            return _error(call_id, name, f"cannot write file: {exc}", "io_error")
        replacements = count if replace_all else 1
        diff = render_diff(content, updated, fromfile=path_raw, tofile=path_raw, max_lines=40)
        added = sum(1 for line in diff.splitlines() if line.startswith("+") and not line.startswith("+++"))
        removed = sum(1 for line in diff.splitlines() if line.startswith("-") and not line.startswith("---"))
        summary = (
            f"Edited {path_raw}: {replacements} replacement(s), +{added} -{removed} lines"
        )
        content_out = summary + (f"\n{diff}" if diff else "")
        return ToolResult(
            tool_call_id=call_id,
            name=name,
            content=content_out,
            ok=True,
            metadata={
                "path": path_raw,
                "replacements": replacements,
                "lines_added": added,
                "lines_removed": removed,
            },
        )

    async def preview_change(self, arguments: Mapping[str, object], context: ToolContext) -> str | None:
        """Full-file diff of what the edit would produce (best-effort)."""
        try:
            path_raw = str(arguments.get("path", ""))
            old_text = str(arguments.get("old_text", ""))
            new_text = str(arguments.get("new_text", ""))
            replace_all = bool(arguments.get("replace_all", False))
            if not path_raw or not old_text or old_text == new_text:
                return None
            resolved = resolve_authorized_roots(context.workspace, path_raw, write_roots_for(context), must_exist=True)
            content, err = _read_text_file(resolved, path_raw, "edit_file", "")
            if err is not None:
                return None
            count = content.count(old_text)
            if count == 0:
                return f"[edit_file {path_raw}: old_text NOT FOUND — the edit would fail]"
            if count > 1 and not replace_all:
                return (
                    f"[edit_file {path_raw}: old_text matches {count} times — "
                    "the edit would fail without replace_all=true]"
                )
            updated = content.replace(old_text, new_text) if replace_all else content.replace(old_text, new_text, 1)
            diff = render_diff(content, updated, fromfile=path_raw, tofile=path_raw)
            label = _root_label(context, resolved)
            if diff:
                return _bound_preview(f"{label}[edit_file: {count} match(es)]\n{diff}")
            return _bound_preview(f"{label}[edit_file {path_raw}: no change]")
        except Exception:  # noqa: BLE001 — preview is best-effort
            return None

    async def state_fingerprint(
        self, arguments: Mapping[str, object], context: ToolContext
    ) -> str | None:
        """Fingerprint of the target's current content (review #20)."""
        try:
            path_raw = str(arguments.get("path", ""))
            if not path_raw:
                return None
            resolved = resolve_authorized_roots(context.workspace, path_raw, write_roots_for(context), must_exist=False)
            return f"{path_raw}\x00{_state_fingerprint(resolved)}"
        except Exception:  # noqa: BLE001 — best-effort; None skips the check
            return None


# ---------------------------------------------------------------------------
# apply_patch
# ---------------------------------------------------------------------------


class PatchError(ValueError):
    """Raised for malformed or unsafe patches; never leaves files changed."""


@dataclass(slots=True)
class _Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: list[tuple[str, str]] = field(default_factory=list)  # (' '|'+'|'-', text)
    old_no_newline: bool = False
    new_no_newline: bool = False

    @property
    def context_block(self) -> list[str]:
        """Lines that must match the file (context + deletions)."""
        return [text for kind, text in self.lines if kind in (" ", "-")]


@dataclass(slots=True)
class _PatchFile:
    old_path: str | None  # None = /dev/null
    new_path: str | None  # None = /dev/null
    hunks: list[_Hunk] = field(default_factory=list)


def _strip_prefix(path: str, prefix: str) -> str:
    if path.startswith(prefix):
        return path[len(prefix):]
    return path


def _parse_patch(patch: str) -> list[_PatchFile]:
    """Parse a unified diff into per-file hunk lists.

    Tolerates ``diff --git``/``index``/mode metadata lines; requires
    well-formed ``---``/``+++`` headers and ``@@`` hunk counts.
    """
    raw = patch.splitlines()
    files: list[_PatchFile] = []
    i = 0
    n = len(raw)
    while i < n:
        line = raw[i]
        if line.startswith("--- "):
            if i + 1 >= n or not raw[i + 1].startswith("+++ "):
                raise PatchError(f"missing '+++' header after '--- ' line {i + 1}")
            old_raw = line[4:].strip()
            new_raw = raw[i + 1][4:].strip()
            old_path = None if old_raw == "/dev/null" else _strip_prefix(old_raw, "a/")
            new_path = None if new_raw == "/dev/null" else _strip_prefix(new_raw, "b/")
            pf = _PatchFile(old_path=old_path, new_path=new_path)
            i += 2
            # consume hunks until the next file section or EOF
            while i < n:
                header = raw[i]
                if header.startswith("--- ") or header.startswith("diff --git "):
                    break
                if not header.startswith("@@ "):
                    i += 1  # skip stray metadata/blank lines between sections
                    continue
                m = _HUNK_RE.match(header)
                if not m:
                    raise PatchError(f"malformed hunk header at line {i + 1}: {header!r}")
                old_start = int(m.group(1))
                old_count = int(m.group(2)) if m.group(2) is not None else 1
                new_start = int(m.group(3))
                new_count = int(m.group(4)) if m.group(4) is not None else 1
                hunk = _Hunk(old_start, old_count, new_start, new_count)
                i += 1
                old_seen = new_seen = 0
                last_kind = ""
                while i < n and (old_seen < old_count or new_seen < new_count):
                    body = raw[i]
                    if not body:
                        body = " "  # empty line == blank context line
                    kind = body[0]
                    if kind == "\\":
                        # "\ No newline at end of file" applies to the
                        # preceding line of the same side.
                        if last_kind == "-":
                            hunk.old_no_newline = True
                        else:
                            hunk.new_no_newline = True
                        i += 1
                        continue
                    if kind not in (" ", "+", "-"):
                        raise PatchError(f"malformed hunk body line {i + 1}: {body!r}")
                    text = body[1:]
                    hunk.lines.append((kind, text))
                    last_kind = kind
                    if kind in (" ", "-"):
                        old_seen += 1
                    if kind in (" ", "+"):
                        new_seen += 1
                    i += 1
                # a no-newline marker may trail the final counted line
                while i < n and raw[i].startswith("\\"):
                    if last_kind == "-":
                        hunk.old_no_newline = True
                    else:
                        hunk.new_no_newline = True
                    i += 1
                if old_seen != old_count or new_seen != new_count:
                    raise PatchError(
                        f"hunk at line counts do not match header "
                        f"(got {old_seen}/{new_seen}, expected {old_count}/{new_count})"
                    )
                pf.hunks.append(hunk)
            if not pf.hunks:
                raise PatchError(f"patch section for {old_path or new_path!r} has no hunks")
            files.append(pf)
        else:
            i += 1  # diff --git / index / mode / rename metadata: ignore
    return files


def _context_matches(lines: list[str], idx: int, hunk: _Hunk) -> bool:
    block = hunk.context_block
    if idx < 0 or idx + len(block) > len(lines):
        return False
    return lines[idx:idx + len(block)] == block


def _find_unique_context(lines: list[str], hunk: _Hunk) -> int | None:
    """Unique position whose lines equal the hunk's context block, else None."""
    block = hunk.context_block
    if not block:
        return None
    matches = [
        idx
        for idx in range(len(lines) - len(block) + 1)
        if lines[idx:idx + len(block)] == block
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def _apply_hunks(lines: list[str], hunks: list[_Hunk], desc: str) -> tuple[list[str], bool]:
    """Apply hunks to ``lines`` in memory.  Returns (new lines, new_no_newline).

    Raises :class:`PatchError` on any mismatch.  Context that does not match
    at the stated position is searched for a unique alternative position
    (git-style offset); ambiguity or absence is an error.
    """
    out: list[str] = []
    cursor = 0
    offset = 0
    new_no_newline = False
    for hunk in hunks:
        if hunk.old_count == 0:
            # Pure insertion: unified-diff convention is that old_start is
            # the 1-based line the insertion follows, so the 0-based
            # insertion index is old_start (+ any prior hunk offset).
            # Verified against diff -U0 and difflib.
            idx = hunk.old_start + offset
            if idx < 0 or idx > len(lines):
                raise PatchError(f"{desc}: insertion position out of range (line {idx + 1})")
            if idx < cursor:
                raise PatchError(f"{desc}: hunks overlap or are out of order")
        else:
            idx = hunk.old_start - 1 + offset
            if not _context_matches(lines, idx, hunk):
                found = _find_unique_context(lines, hunk)
                if found is None:
                    raise PatchError(
                        f"{desc}: hunk context does not match at line {hunk.old_start} "
                        "and no unique alternative position exists"
                    )
                idx = found
            if idx < cursor:
                raise PatchError(f"{desc}: hunks overlap or are out of order")
            offset = idx - (hunk.old_start - 1)
        out.extend(lines[cursor:idx])
        for kind, text in hunk.lines:
            if kind == "+":
                out.append(text)
            elif kind == " ":
                out.append(text)
            # '-' lines are consumed (deletions) and not emitted
        cursor = idx + hunk.old_count
        if hunk.new_no_newline:
            new_no_newline = True
    out.extend(lines[cursor:])
    return out, new_no_newline


def _validate_patch_target(
    base: Path, raw: str, *, kind: str
) -> Path:
    """Authorize one patch target path against the workspace base.

    Patch targets must be relative, traversal-free, and resolve inside the
    authorized workspace (spec §6.6: reject absolute paths, traversal,
    symlink escapes).
    """
    if not raw:
        raise PatchError(f"{kind}: empty target path")
    if raw.startswith(("/", "\\")) or ":" in raw.split("/", 1)[0]:
        raise PatchError(f"{kind}: absolute paths are not allowed in patches: {raw}")
    parts = Path(raw).parts
    if ".." in parts:
        raise PatchError(f"{kind}: traversal is not allowed in patches: {raw}")
    try:
        resolved = resolve_authorized_path(base, raw, must_exist=False)
    except (WorkspacePathError, OSError) as exc:
        raise PatchError(f"{kind}: {exc}") from exc
    return resolved


def _build_new_texts(
    base: Path, files: list[_PatchFile]
) -> list[tuple[Path, str, str, int, int]]:
    """Validate every target and compute every new content in memory.

    Returns a list of ``(resolved_path, rel_display, new_text, added,
    removed)``.  Raises :class:`PatchError` before anything is written.
    """
    prepared: list[tuple[Path, str, str, int, int]] = []
    seen: set[Path] = set()
    for pf in files:
        if pf.old_path is None and pf.new_path is None:
            raise PatchError("patch section has no usable target path")
        if pf.new_path is None:
            raise PatchError(
                f"deletion of {pf.old_path} is not supported by apply_patch "
                "(new path is /dev/null)"
            )
        if pf.old_path is not None and pf.old_path != pf.new_path:
            raise PatchError(
                f"renames are not supported by apply_patch ({pf.old_path} -> {pf.new_path})"
            )
        target = _validate_patch_target(base, pf.new_path, kind=f"patch target {pf.new_path}")
        if target in seen:
            raise PatchError(f"patch target listed twice: {pf.new_path}")
        seen.add(target)
        rel = str(target.relative_to(base)) if target != base else pf.new_path
        if pf.old_path is None:
            # creation: target must not exist
            if target.exists():
                raise PatchError(f"{rel}: already exists; patch expects to create it")
            old_lines: list[str] = []
            old_text = ""
        else:
            if not target.exists():
                raise PatchError(f"{rel}: file does not exist (patch expects to modify it)")
            if target.is_dir():
                raise PatchError(f"{rel}: is a directory")
            old_text, err = _read_text_file(target, rel, "apply_patch", "")
            if err is not None:
                raise PatchError(f"{rel}: {err.content}")
            if "\r\n" in old_text:
                raise PatchError(f"{rel}: CRLF line endings are not supported (LF only)")
            old_lines = old_text.splitlines()
        for hunk in pf.hunks:
            if pf.old_path is None and hunk.old_count != 0:
                raise PatchError(f"{rel}: creation patch hunk must not remove lines")
        try:
            new_lines, new_no_newline = _apply_hunks(old_lines, pf.hunks, rel)
        except PatchError as exc:
            raise PatchError(str(exc)) from exc
        if new_lines:
            new_text = "\n".join(new_lines) + ("" if new_no_newline else "\n")
        else:
            new_text = ""  # every line removed: the file becomes empty
        added = sum(1 for h in pf.hunks for kind, _ in h.lines if kind == "+")
        removed = sum(1 for h in pf.hunks for kind, _ in h.lines if kind == "-")
        prepared.append((target, rel, new_text, added, removed))
    return prepared


class ApplyPatchTool(Tool):
    """Apply a validated unified diff to authorized workspace files."""

    state_binding = True  # review #2: approval binds to every patch target

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="apply_patch",
            description=(
                "Apply a unified diff (---/+++/@@ hunks) to files inside the "
                "authorized workspace. Paths in the patch are resolved relative "
                "to 'path' (a workspace directory). Targets must be relative, "
                "traversal-free, and inside the workspace; CRLF files, renames "
                "and deletions are rejected. The whole patch is validated and "
                "applied in memory first (all-or-nothing). Returns a diff "
                "summary; requires approval in ask mode."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "format": "path", "default": "."},
                    "patch": {"type": "string", "minLength": 1, "maxLength": 512_000},
                },
                "required": ["patch"],
            },
            risk="medium",
            group="filesystem",
            parallel_safe=False,
        )

    async def execute(self, arguments: Mapping[str, object], context: ToolContext) -> ToolResult:
        call_id = str(arguments.get("_call_id", ""))
        name = "apply_patch"
        if context.cancel_event is not None and context.cancel_event.is_set():
            return _cancelled(call_id, name)
        path_raw = str(arguments.get("path", ".") or ".")
        patch = str(arguments.get("patch", ""))
        if not patch.strip():
            return _error(call_id, name, "patch is required", "invalid_arguments")
        if len(patch.encode("utf-8")) > _MAX_PATCH_BYTES:
            return _error(
                call_id, name, f"patch exceeds the {_MAX_PATCH_BYTES}-byte limit", "invalid_arguments"
            )
        try:
            base = resolve_authorized_roots(context.workspace, path_raw, write_roots_for(context), must_exist=True)
        except (WorkspacePathError, OSError) as exc:
            return _error(call_id, name, str(exc), "path_denied")
        if not base.is_dir():
            return _error(call_id, name, f"{path_raw} is not a directory", "invalid_path")
        try:
            files = _parse_patch(patch)
        except PatchError as exc:
            return _error(call_id, name, f"malformed patch: {exc}", "patch_error")
        if not files:
            return _error(call_id, name, "patch contains no file changes", "patch_error")
        try:
            prepared = _build_new_texts(base, files)
        except PatchError as exc:
            return _error(call_id, name, str(exc), "patch_error")
        # H-07: every patch target must clear the write deny list (checked
        # before any write, so the all-or-nothing guarantee is preserved).
        denylist = write_denylist_for(context)
        for target, rel, _new_text, _added, _removed in prepared:
            offender = check_write_denylist(target, denylist)
            if offender is not None:
                return _denylist_error(call_id, name, rel, offender, applied=True)
        # All targets validated and all hunks applied in memory; write now.
        # Review #1: re-verify the approved fingerprint before any write.
        mismatch = await _expect_fp_mismatch(self, arguments, context, call_id, name)
        if mismatch is not None:
            return mismatch
        written: list[str] = []
        for target, rel, new_text, _added, _removed in prepared:
            try:
                atomic_write_text(target, new_text)
            except OSError as exc:
                return _error(
                    call_id, name,
                    f"cannot write {rel} (already written: {', '.join(written) or 'none'}): {exc}",
                    "io_error",
                )
            written.append(rel)
        summary_lines = []
        total_added = total_removed = 0
        for target, rel, new_text, added, removed in prepared:
            total_added += added
            total_removed += removed
            summary_lines.append(f"{rel}: +{added} -{removed}")
        header = f"Applied patch to {len(prepared)} file(s): {', '.join(written)} (+{total_added} -{total_removed})"
        return ToolResult(
            tool_call_id=call_id,
            name=name,
            content=header + "\n" + "\n".join(summary_lines),
            ok=True,
            truncated=False,
            metadata={
                "files": written,
                "lines_added": total_added,
                "lines_removed": total_removed,
            },
        )

    async def preview_change(self, arguments: Mapping[str, object], context: ToolContext) -> str | None:
        """Validated patch summary + bounded diff, for the approval prompt."""
        try:
            path_raw = str(arguments.get("path", ".") or ".")
            patch = str(arguments.get("patch", ""))
            if not patch.strip():
                return None
            base = resolve_authorized_roots(context.workspace, path_raw, write_roots_for(context), must_exist=True)
            if not base.is_dir():
                return None
            files = _parse_patch(patch)
            if not files:
                return "[apply_patch: patch contains no file changes]"
            prepared = _build_new_texts(base, files)
            # §6.3 step 10: label the prompt when any target leaves the
            # primary workspace.
            label = (
                "[write root] "
                if any(_root_label(context, target) for target, _r, _t, _a, _b in prepared)
                else ""
            )
            lines = [f"{label}[apply_patch: {len(prepared)} file(s)]"]
            for _target, rel, new_text, added, removed in prepared:
                lines.append(f"  {rel}: +{added} -{removed}")
            # bounded combined diff (per file, then truncated overall)
            for target, rel, new_text, _a, _r in prepared:
                old_text = ""
                if target.is_file():
                    old_text, err = _read_text_file(target, rel, "apply_patch", "")
                    if err is not None:
                        old_text = ""
                diff = render_diff(old_text, new_text, fromfile=rel, tofile=rel, max_lines=20)
                if diff:
                    lines.append(diff)
            return _bound_preview("\n".join(lines))
        except PatchError as exc:
            return _bound_preview(f"[apply_patch would FAIL: {exc}]")
        except Exception:  # noqa: BLE001 — preview is best-effort
            return None

    async def state_fingerprint(
        self, arguments: Mapping[str, object], context: ToolContext
    ) -> str | None:
        """Fingerprint of every patch target's current content (review #20)."""
        try:
            path_raw = str(arguments.get("path", ".") or ".")
            patch = str(arguments.get("patch", ""))
            if not patch.strip():
                return None
            base = resolve_authorized_roots(context.workspace, path_raw, write_roots_for(context), must_exist=False)
            files = _parse_patch(patch)
            parts: list[str] = []
            for pf in files:
                raw = pf.new_path or pf.old_path
                if not raw:
                    continue
                try:
                    resolved = _validate_patch_target(base, raw, kind="fingerprint")
                except PatchError:
                    resolved = None
                parts.append(f"{raw}\x00{_state_fingerprint(resolved)}")
            if not parts:
                return None
            return hashlib.sha256("\x01".join(sorted(parts)).encode()).hexdigest()[:16]
        except Exception:  # noqa: BLE001 — best-effort; None skips the check
            return None


def default_editing_tools() -> list[Tool]:
    """The step-4 file modification tool set."""
    return [WriteFileTool(), EditFileTool(), ApplyPatchTool()]