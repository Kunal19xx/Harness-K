"""Read-only filesystem tools (spec §6.6, step 2 subset).

All paths resolve within the authorized workspace root handed to the tool
via :class:`~tools.protocol.ToolContext`.  Symlink escapes and traversal
are rejected.  The write/edit/patch tools live in :mod:`tools.editing`
(step 4) and share :func:`resolve_authorized_path` below.

Output is bounded and treated as untrusted: the agent loop delimits it as
tool output in later model messages.
"""
from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Mapping

from tools.protocol import Tool, ToolContext, ToolResult, ToolSpec

# Directories never recursed into or searched unless explicitly requested.
_IGNORED_DIRS = frozenset(
    {".git", ".hg", ".svn", "__pycache__", "node_modules", ".venv", "venv", ".mypy_cache", ".pytest_cache", "dist", "build"}
)
_MAX_BINARY_PROBE = 8192
_MAX_FILE_SIZE_FOR_SEARCH = 2 * 1024 * 1024  # 2 MiB


class WorkspacePathError(ValueError):
    """Raised when a path escapes the authorized workspace."""


def resolve_authorized_path(root: Path, raw: str, *, must_exist: bool = False) -> Path:
    """Resolve ``raw`` within ``root``, rejecting traversal and symlink
    escapes.  Absolute paths must still land inside the workspace.

    Note: full time-of-check/time-of-use hardening (rechecks immediately
    before access) arrives with the sandbox work in step 3/4; this helper
    resolves symlinks and enforces containment now.
    """
    root_resolved = Path(root).resolve()
    candidate = Path(raw)
    if candidate.is_absolute():
        target = candidate
    else:
        target = root_resolved / candidate
    resolved = target.resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise WorkspacePathError(f"path escapes the authorized workspace: {raw}")
    if must_exist and not resolved.exists():
        raise WorkspacePathError(f"path does not exist: {raw}")
    return resolved


def _error(call_id: str, name: str, message: str, code: str = "tool_error") -> ToolResult:
    return ToolResult(tool_call_id=call_id, name=name, content=message, ok=False, error_code=code)


def _context_or_default(context: ToolContext | None) -> ToolContext:
    if context is not None:
        return context
    return ToolContext(session_id="", workspace=Path.cwd())


class ReadFileTool(Tool):
    """Read a bounded text range from an authorized workspace file."""

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="read_file",
            description=(
                "Read a bounded range of UTF-8 text from a file inside the "
                "authorized workspace. Rejects directories, binary files, and "
                "paths outside the workspace. Use offset/limit to page "
                "through large files."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "format": "path", "minLength": 1, "maxLength": 1024},
                    "offset": {"type": "integer", "minimum": 0, "default": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50_000, "default": 20_000},
                },
                "required": ["path"],
            },
            risk="low",
            group="filesystem",
            parallel_safe=True,
        )

    async def execute(self, arguments: Mapping[str, object], context: ToolContext) -> ToolResult:
        call_id = str(arguments.get("_call_id", ""))
        name = "read_file"
        path_raw = str(arguments.get("path", ""))
        offset = int(arguments.get("offset", 0) or 0)
        limit = int(arguments.get("limit", 20_000) or 20_000)
        if not path_raw:
            return _error(call_id, name, "path is required", "invalid_arguments")
        try:
            resolved = resolve_authorized_path(context.workspace, path_raw, must_exist=True)
        except (WorkspacePathError, OSError) as exc:
            return _error(call_id, name, str(exc), "path_denied")
        if resolved.is_dir():
            return _error(call_id, name, f"{path_raw} is a directory", "invalid_path")
        try:
            size = resolved.stat().st_size
        except OSError as exc:
            return _error(call_id, name, f"cannot stat file: {exc}", "io_error")
        if offset >= size:
            return ToolResult(
                tool_call_id=call_id,
                name=name,
                content="",
                ok=True,
                metadata={"path": path_raw, "offset": offset, "total_size": size, "eof": True},
            )
        try:
            with resolved.open("rb") as fh:
                fh.seek(offset)
                chunk = fh.read(limit + 1)
        except OSError as exc:
            return _error(call_id, name, f"cannot read file: {exc}", "io_error")
        truncated = len(chunk) > limit
        chunk = chunk[:limit]
        if b"\0" in chunk[:_MAX_BINARY_PROBE]:
            return _error(call_id, name, f"{path_raw} appears to be a binary file", "binary_file")
        try:
            text = chunk.decode("utf-8")
        except UnicodeDecodeError:
            return _error(call_id, name, f"{path_raw} is not valid UTF-8 text", "binary_file")
        return ToolResult(
            tool_call_id=call_id,
            name=name,
            content=text,
            ok=True,
            truncated=truncated,
            metadata={
                "path": path_raw,
                "offset": offset,
                "bytes_read": len(chunk),
                "total_size": size,
                "eof": not truncated,
            },
        )


class ListDirectoryTool(Tool):
    """List authorized workspace entries with bounded output."""

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="list_directory",
            description=(
                "List entries of a directory inside the authorized workspace "
                "with names, types, and sizes. Does not follow symlinks or "
                "recurse into ignored directories (e.g. .git, node_modules)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "format": "path", "default": "."},
                    "recursive": {"type": "boolean", "default": False},
                    "max_entries": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 200},
                },
                "required": [],
            },
            risk="low",
            group="filesystem",
            parallel_safe=True,
        )

    async def execute(self, arguments: Mapping[str, object], context: ToolContext) -> ToolResult:
        call_id = str(arguments.get("_call_id", ""))
        name = "list_directory"
        path_raw = str(arguments.get("path", ".") or ".")
        recursive = bool(arguments.get("recursive", False))
        max_entries = int(arguments.get("max_entries", 200) or 200)
        try:
            resolved = resolve_authorized_path(context.workspace, path_raw, must_exist=True)
        except (WorkspacePathError, OSError) as exc:
            return _error(call_id, name, str(exc), "path_denied")
        if not resolved.is_dir():
            return _error(call_id, name, f"{path_raw} is not a directory", "invalid_path")

        lines: list[str] = []
        truncated = False
        if recursive:
            for dirpath, dirnames, filenames in _walk_bounded(resolved):
                dirnames.sort()
                rel = Path(dirpath).relative_to(resolved)
                prefix = "" if str(rel) == "." else f"{rel}/"
                for entry in sorted(dirnames) + sorted(filenames):
                    if len(lines) >= max_entries:
                        truncated = True
                        break
                    full = Path(dirpath) / entry
                    kind = "dir" if full.is_dir() else "file"
                    size = _safe_size(full)
                    lines.append(f"{kind}\t{prefix}{entry}\t{size}")
                if truncated:
                    break
        else:
            try:
                entries = sorted(resolved.iterdir(), key=lambda p: p.name)
            except OSError as exc:
                return _error(call_id, name, f"cannot list directory: {exc}", "io_error")
            for entry in entries:
                if len(lines) >= max_entries:
                    truncated = True
                    break
                try:
                    if entry.is_symlink():
                        kind = "symlink"
                    elif entry.is_dir():
                        kind = "dir"
                    else:
                        kind = "file"
                except OSError:
                    kind = "unknown"
                size = _safe_size(entry) if kind == "file" else ""
                lines.append(f"{kind}\t{entry.name}\t{size}")

        header = f"Directory: {path_raw} ({len(lines)} entries)"
        content = header + ("\n" + "\n".join(lines) if lines else "")
        if truncated:
            content += f"\n[output truncated at {max_entries} entries]"
        return ToolResult(
            tool_call_id=call_id,
            name=name,
            content=content,
            ok=True,
            truncated=truncated,
            metadata={"path": path_raw, "entries": len(lines)},
        )


def _walk_bounded(root: Path):
    """os.walk that skips ignored directories and symlinked directories."""
    for dirpath, dirnames, filenames in _raw_walk(root):
        dirnames[:] = [d for d in dirnames if d not in _IGNORED_DIRS and not (Path(dirpath) / d).is_symlink()]
        yield dirpath, dirnames, filenames


def _raw_walk(root: Path):
    import os

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        yield dirpath, dirnames, filenames


def _safe_size(path: Path) -> str:
    try:
        return str(path.stat().st_size)
    except OSError:
        return "?"


class SearchFilesTool(Tool):
    """Search text files in the authorized workspace (ripgrep or fallback)."""

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="search_files",
            description=(
                "Search file contents inside the authorized workspace for a "
                "literal substring. Returns matching file:line:content rows. "
                "Hidden and ignored directories are skipped."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1, "maxLength": 512},
                    "path": {"type": "string", "format": "path", "default": "."},
                    "glob": {"type": "string", "maxLength": 256},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 200, "default": 50},
                },
                "required": ["query"],
            },
            risk="low",
            group="filesystem",
            parallel_safe=True,
        )

    async def execute(self, arguments: Mapping[str, object], context: ToolContext) -> ToolResult:
        call_id = str(arguments.get("_call_id", ""))
        name = "search_files"
        query = str(arguments.get("query", ""))
        path_raw = str(arguments.get("path", ".") or ".")
        glob = arguments.get("glob")
        max_results = int(arguments.get("max_results", 50) or 50)
        if not query:
            return _error(call_id, name, "query is required", "invalid_arguments")
        try:
            resolved = resolve_authorized_path(context.workspace, path_raw, must_exist=True)
        except (WorkspacePathError, OSError) as exc:
            return _error(call_id, name, str(exc), "path_denied")
        if not resolved.is_dir():
            return _error(call_id, name, f"{path_raw} is not a directory", "invalid_path")

        cancel = context.cancel_event
        if cancel is not None and cancel.is_set():
            return _error(call_id, name, "cancelled", "cancelled")

        if shutil.which("rg"):
            rows, truncated = await self._search_ripgrep(
                query, resolved, glob, max_results, cancel
            )
        else:
            rows, truncated = await self._search_python(query, resolved, glob, max_results, cancel)

        content = "\n".join(rows) if rows else "No matches."
        if truncated:
            content += f"\n[output truncated at {max_results} matches]"
        return ToolResult(
            tool_call_id=call_id,
            name=name,
            content=content,
            ok=True,
            truncated=truncated,
            metadata={"query": query, "path": path_raw, "matches": len(rows)},
        )

    async def _search_ripgrep(self, query, root, glob, max_results, cancel):
        argv = [
            "rg",
            "--fixed-strings",
            "--line-number",
            "--no-heading",
            "--color",
            "never",
            "--max-columns",
            "300",
            "--max-filesize",
            str(_MAX_FILE_SIZE_FOR_SEARCH),
            # Ignore any ripgrep config file so results are deterministic and
            # cannot be altered by the environment the agent runs in.
            "--no-config",
            # Hidden files and .gitignore'd paths are skipped by default,
            # per spec: do not search hidden directories unless requested.
        ]
        if glob:
            argv += ["--glob", glob]
        # `--` terminates option parsing: a query that begins with "-" (e.g.
        # "-TODO" or "--flag") must be searched literally, not parsed as an
        # rg option (without it, "-TODO" is read as the file-type flag -T ODO).
        argv += ["--", query, str(root)]
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        rows: list[str] = []
        truncated = False
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    proc.kill()
                    break
                line = await proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", "replace").rstrip("\n")
                if len(rows) >= max_results:
                    truncated = True
                    proc.kill()
                    break
                rel = text.replace(str(root) + "/", "", 1)
                rows.append(rel[:400])
        finally:
            if proc.returncode is None:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    proc.kill()
        return rows, truncated

    async def _search_python(self, query, root, glob, max_results, cancel):
        import fnmatch

        rows: list[str] = []
        truncated = False
        for dirpath, dirnames, filenames in _walk_bounded(root):
            dirnames[:] = [d for d in dirnames if d not in _IGNORED_DIRS]
            for filename in sorted(filenames):
                if glob and not fnmatch.fnmatch(filename, glob):
                    continue
                if len(rows) >= max_results:
                    truncated = True
                    break
                full = Path(dirpath) / filename
                if full.is_symlink():
                    continue
                try:
                    if full.stat().st_size > _MAX_FILE_SIZE_FOR_SEARCH:
                        continue
                    data = full.read_bytes()
                except OSError:
                    continue
                if b"\0" in data[:_MAX_BINARY_PROBE]:
                    continue
                try:
                    text = data.decode("utf-8")
                except UnicodeDecodeError:
                    continue
                rel = full.relative_to(root)
                for lineno, line in enumerate(text.splitlines(), 1):
                    if query in line:
                        rows.append(f"{rel}:{lineno}:{line.strip()[:300]}")
                        if len(rows) >= max_results:
                            truncated = True
                            break
                if truncated:
                    break
            if truncated:
                break
            if cancel is not None and cancel.is_set():
                truncated = True
                break
        return rows, truncated


def default_filesystem_tools() -> list[Tool]:
    """The step-2 read-only tool set."""
    return [ReadFileTool(), ListDirectoryTool(), SearchFilesTool()]