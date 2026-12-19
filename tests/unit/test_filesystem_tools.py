"""Step 2 unit tests: read-only filesystem tools and workspace path rules."""
from __future__ import annotations

import asyncio

import pytest

from tools.filesystem import (
    ListDirectoryTool,
    ReadFileTool,
    SearchFilesTool,
    WorkspacePathError,
    default_filesystem_tools,
    resolve_authorized_path,
)
from tools.protocol import ToolContext


@pytest.fixture()
def workspace(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hello')\nprint('world')\n")
    (tmp_path / "src" / "util.py").write_text("def helper():\n    return 42\n")
    (tmp_path / "README.md").write_text("# Test workspace\nhello again\n")
    (tmp_path / "src" / ".git").mkdir()
    (tmp_path / "src" / ".git" / "config").write_text("[core]\n")
    return tmp_path


def ctx(workspace) -> ToolContext:
    return ToolContext(session_id="s1", workspace=workspace)


class TestResolveAuthorizedPath:
    def test_relative_inside(self, workspace):
        assert resolve_authorized_path(workspace, "src/main.py") == workspace / "src" / "main.py"

    def test_dot(self, workspace):
        assert resolve_authorized_path(workspace, ".") == workspace.resolve()

    def test_traversal_rejected(self, workspace):
        with pytest.raises(WorkspacePathError):
            resolve_authorized_path(workspace, "../secrets")

    def test_absolute_outside_rejected(self, workspace):
        with pytest.raises(WorkspacePathError):
            resolve_authorized_path(workspace, "/etc/passwd")

    def test_absolute_inside_allowed(self, workspace):
        target = workspace / "src" / "main.py"
        assert resolve_authorized_path(workspace, str(target)) == target

    def test_symlink_escape_rejected(self, workspace, tmp_path_factory):
        outside = tmp_path_factory.mktemp("outside")
        (outside / "secret.txt").write_text("secret")
        link = workspace / "link"
        link.symlink_to(outside / "secret.txt")
        with pytest.raises(WorkspacePathError):
            resolve_authorized_path(workspace, "link")

    def test_must_exist(self, workspace):
        with pytest.raises(WorkspacePathError):
            resolve_authorized_path(workspace, "ghost.txt", must_exist=True)


class TestReadFile:
    @pytest.mark.anyio
    async def test_read_full(self, workspace):
        tool = ReadFileTool()
        result = await tool.execute({"path": "src/main.py", "_call_id": "c1"}, ctx(workspace))
        assert result.ok
        assert "hello" in result.content
        assert result.metadata["eof"] is True

    @pytest.mark.anyio
    async def test_offset_limit(self, workspace):
        tool = ReadFileTool()
        result = await tool.execute(
            {"path": "src/main.py", "offset": 1, "limit": 4, "_call_id": "c1"}, ctx(workspace)
        )
        assert result.ok
        assert result.content == "rint"
        assert result.truncated is True
        assert result.metadata["eof"] is False

    @pytest.mark.anyio
    async def test_offset_past_eof(self, workspace):
        tool = ReadFileTool()
        result = await tool.execute(
            {"path": "README.md", "offset": 9999, "_call_id": "c1"}, ctx(workspace)
        )
        assert result.ok
        assert result.metadata["eof"] is True

    @pytest.mark.anyio
    async def test_directory_rejected(self, workspace):
        tool = ReadFileTool()
        result = await tool.execute({"path": "src", "_call_id": "c1"}, ctx(workspace))
        assert not result.ok
        assert result.error_code == "invalid_path"

    @pytest.mark.anyio
    async def test_escape_rejected(self, workspace):
        tool = ReadFileTool()
        result = await tool.execute({"path": "../outside.txt", "_call_id": "c1"}, ctx(workspace))
        assert not result.ok
        assert result.error_code == "path_denied"

    @pytest.mark.anyio
    async def test_missing_file(self, workspace):
        tool = ReadFileTool()
        result = await tool.execute({"path": "ghost.txt", "_call_id": "c1"}, ctx(workspace))
        assert not result.ok
        assert result.error_code == "path_denied"

    @pytest.mark.anyio
    async def test_binary_rejected(self, workspace):
        (workspace / "blob.bin").write_bytes(b"\x00\x01\x02binary")
        tool = ReadFileTool()
        result = await tool.execute({"path": "blob.bin", "_call_id": "c1"}, ctx(workspace))
        assert not result.ok
        assert result.error_code == "binary_file"

    @pytest.mark.anyio
    async def test_multibyte_cut_at_limit_does_not_fail(self, workspace):
        # M-04: a limit that cuts a multibyte character mid-sequence must
        # not report a valid text file as binary; the incomplete trailing
        # sequence is dropped and bytes_read still reports the bytes
        # consumed from the file, so paging continues correctly.
        (workspace / "uni.txt").write_bytes("aé€z".encode("utf-8"))
        tool = ReadFileTool()
        # bytes: a(1) é(2) €(3) z(1); limit 2 cuts inside é
        result = await tool.execute(
            {"path": "uni.txt", "offset": 0, "limit": 2, "_call_id": "c1"}, ctx(workspace)
        )
        assert result.ok
        assert result.error_code is None
        assert result.content == "a"
        assert result.truncated is True
        assert result.metadata["bytes_read"] == 2

    @pytest.mark.anyio
    async def test_multibyte_cut_at_offset_skips_continuation(self, workspace):
        # M-04: an offset landing mid-character skips the leading
        # continuation bytes instead of failing the decode.
        (workspace / "uni.txt").write_bytes("aé€z".encode("utf-8"))
        tool = ReadFileTool()
        # offset 2 lands inside é (its second byte is a continuation byte)
        result = await tool.execute(
            {"path": "uni.txt", "offset": 2, "limit": 10, "_call_id": "c1"}, ctx(workspace)
        )
        assert result.ok
        assert result.content == "€z"
        assert result.metadata["eof"] is True

    @pytest.mark.anyio
    async def test_invalid_utf8_still_rejected(self, workspace):
        # The boundary tolerance applies only to range cuts; genuinely
        # invalid UTF-8 from offset 0 is still a binary file.
        (workspace / "bad.bin").write_bytes(b"ok\x80\x80\xff")
        tool = ReadFileTool()
        result = await tool.execute({"path": "bad.bin", "_call_id": "c1"}, ctx(workspace))
        assert not result.ok
        assert result.error_code == "binary_file"


class TestListDirectory:
    @pytest.mark.anyio
    async def test_basic(self, workspace):
        tool = ListDirectoryTool()
        result = await tool.execute({"path": ".", "_call_id": "c1"}, ctx(workspace))
        assert result.ok
        assert "dir\tsrc" in result.content
        assert "file\tREADME.md" in result.content

    @pytest.mark.anyio
    async def test_recursive_skips_ignored(self, workspace):
        tool = ListDirectoryTool()
        result = await tool.execute(
            {"path": ".", "recursive": True, "_call_id": "c1"}, ctx(workspace)
        )
        assert result.ok
        assert "main.py" in result.content
        assert ".git" not in result.content

    @pytest.mark.anyio
    async def test_max_entries_truncates(self, workspace):
        tool = ListDirectoryTool()
        result = await tool.execute(
            {"path": ".", "max_entries": 1, "_call_id": "c1"}, ctx(workspace)
        )
        assert result.ok
        assert result.truncated is True
        assert "truncated" in result.content


class TestSearchFiles:
    @pytest.mark.anyio
    async def test_finds_matches(self, workspace):
        tool = SearchFilesTool()
        result = await tool.execute({"query": "return 42", "_call_id": "c1"}, ctx(workspace))
        assert result.ok
        assert "util.py" in result.content
        assert "return 42" in result.content

    @pytest.mark.anyio
    async def test_no_matches(self, workspace):
        tool = SearchFilesTool()
        result = await tool.execute({"query": "zzz-not-there", "_call_id": "c1"}, ctx(workspace))
        assert result.ok
        assert "No matches" in result.content

    @pytest.mark.anyio
    async def test_max_results(self, workspace):
        tool = SearchFilesTool()
        result = await tool.execute(
            {"query": "print", "max_results": 1, "_call_id": "c1"}, ctx(workspace)
        )
        assert result.ok
        assert result.metadata["matches"] == 1
        assert result.truncated is True

    @pytest.mark.anyio
    async def test_cancelled(self, workspace):
        cancel = asyncio.Event()
        cancel.set()
        tool = SearchFilesTool()
        result = await tool.execute(
            {"query": "print", "_call_id": "c1"},
            ToolContext(session_id="s", workspace=workspace, cancel_event=cancel),
        )
        assert not result.ok
        assert result.error_code == "cancelled"

    @pytest.mark.anyio
    async def test_query_starting_with_dash_is_searched_literally(self, workspace):
        """A query beginning with '-' must be searched literally.  Without the
        `--` terminator, ripgrep would parse e.g. "-TODO" as the file-type flag
        (-T ODO) and silently return no matches.  With ripgrep installed this
        exercises the rg backend; the python fallback is literal either way.
        """
        (workspace / "notes.txt").write_text("TODO: -TODO needs a fix\n- dashed line\n")
        tool = SearchFilesTool()
        result = await tool.execute({"query": "-TODO", "_call_id": "c1"}, ctx(workspace))
        assert result.ok
        assert "notes.txt" in result.content
        assert "-TODO" in result.content
        assert result.metadata["matches"] >= 1


class TestDefaultTools:
    def test_step2_set(self):
        tools = default_filesystem_tools()
        assert [t.spec().name for t in tools] == ["read_file", "list_directory", "search_files"]
        for tool in tools:
            spec = tool.spec()
            assert spec.risk == "low"
            assert spec.group == "filesystem"
            assert spec.parallel_safe is True