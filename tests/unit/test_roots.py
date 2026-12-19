"""§6 multi-root tests: extra read/write directories for the file tools.

Covers the roots-aware resolver, the read/write tool root lists (§6.3 steps
5-7), the H-07 deny list inside write roots, and the approval-prompt label
(§6.3 step 10).
"""
from __future__ import annotations

import pytest

from tools.editing import ApplyPatchTool, EditFileTool, WriteFileTool
from tools.filesystem import (
    WorkspacePathError,
    read_roots_for,
    resolve_authorized_roots,
    write_roots_for,
)
from tools.protocol import ToolContext


@pytest.fixture()
def roots(tmp_path):
    """Primary workspace + one read root + one write root, all populated."""
    primary = tmp_path / "ws"
    primary.mkdir()
    (primary / "main.py").write_text("print('hi')\n")
    read = tmp_path / "read"
    read.mkdir()
    (read / "lib.py").write_text("X = 1\n")
    write = tmp_path / "write"
    write.mkdir()
    (write / "out.py").write_text("Y = 2\n")
    return primary, read, write


def ctx(primary, read, write) -> ToolContext:
    return ToolContext(
        session_id="s1", workspace=primary, read_roots=(read,), write_roots=(write,)
    )


class TestResolveAuthorizedRoots:
    def test_relative_inside_primary(self, roots):
        primary, read, write = roots
        assert (
            resolve_authorized_roots(primary, "main.py", (read, write))
            == primary / "main.py"
        )

    def test_absolute_inside_read_root(self, roots):
        primary, read, write = roots
        assert (
            resolve_authorized_roots(primary, str(read / "lib.py"), (read, write))
            == read / "lib.py"
        )

    def test_absolute_inside_write_root(self, roots):
        primary, read, write = roots
        assert (
            resolve_authorized_roots(primary, str(write / "out.py"), (read, write))
            == write / "out.py"
        )

    def test_absolute_outside_roots_rejected(self, roots):
        primary, read, write = roots
        with pytest.raises(WorkspacePathError) as excinfo:
            resolve_authorized_roots(primary, "/etc/passwd", (read, write))
        # The error lists the allowed roots (and nothing else).
        message = str(excinfo.value)
        assert str(primary) in message
        assert str(read) in message
        assert str(write) in message

    def test_relative_traversal_rejected(self, roots):
        primary, read, write = roots
        with pytest.raises(WorkspacePathError):
            resolve_authorized_roots(primary, "../secrets", (read, write))

    def test_absolute_traversal_rejected_by_containment(self, roots):
        primary, read, write = roots
        with pytest.raises(WorkspacePathError):
            resolve_authorized_roots(primary, str(read / ".." / "secret"), (read, write))

    def test_symlink_escape_from_read_root_rejected(self, roots, tmp_path_factory):
        # §6.4: symlink resolution stays on; a link in a read root pointing
        # outside every root is denied.
        primary, read, write = roots
        outside = tmp_path_factory.mktemp("outside")
        (outside / "secret.txt").write_text("secret")
        link = read / "leak"
        link.symlink_to(outside / "secret.txt")
        with pytest.raises(WorkspacePathError):
            resolve_authorized_roots(primary, str(link), (read, write))

    def test_symlink_into_another_root_allowed(self, roots):
        # A link whose target is itself inside an authorized root is fine.
        primary, read, write = roots
        link = read / "to-write"
        link.symlink_to(write / "out.py")
        assert (
            resolve_authorized_roots(primary, str(link), (read, write))
            == write / "out.py"
        )

    def test_must_exist(self, roots):
        primary, read, write = roots
        with pytest.raises(WorkspacePathError):
            resolve_authorized_roots(primary, str(read / "ghost.py"), (read, write), must_exist=True)


class TestRootListHelpers:
    def test_read_roots_include_workspace_and_both_lists(self, roots):
        primary, read, write = roots
        assert read_roots_for(ctx(primary, read, write)) == (primary, read, write)

    def test_write_roots_exclude_read_roots(self, roots):
        primary, read, write = roots
        assert write_roots_for(ctx(primary, read, write)) == (primary, write)

    def test_defaults_are_empty(self, tmp_path):
        context = ToolContext(session_id="s1", workspace=tmp_path)
        assert context.read_roots == ()
        assert context.write_roots == ()
        assert read_roots_for(context) == (tmp_path,)
        assert write_roots_for(context) == (tmp_path,)


class TestReadToolsWithRoots:
    @pytest.mark.anyio
    async def test_read_file_absolute_in_read_root(self, roots):
        from tools.filesystem import ReadFileTool

        primary, read, write = roots
        tool = ReadFileTool()
        result = await tool.execute(
            {"path": str(read / "lib.py"), "_call_id": "c1"}, ctx(primary, read, write)
        )
        assert result.ok
        assert "X = 1" in result.content

    @pytest.mark.anyio
    async def test_list_directory_read_root(self, roots):
        from tools.filesystem import ListDirectoryTool

        primary, read, write = roots
        tool = ListDirectoryTool()
        result = await tool.execute(
            {"path": str(read), "_call_id": "c1"}, ctx(primary, read, write)
        )
        assert result.ok
        assert "lib.py" in result.content

    @pytest.mark.anyio
    async def test_search_files_in_read_root(self, roots):
        from tools.filesystem import SearchFilesTool

        primary, read, write = roots
        tool = SearchFilesTool()
        result = await tool.execute(
            {"query": "X", "path": str(read), "_call_id": "c1"},
            ctx(primary, read, write),
        )
        assert result.ok
        assert "lib.py" in result.content

    @pytest.mark.anyio
    async def test_read_outside_roots_denied(self, roots):
        from tools.filesystem import ReadFileTool

        primary, read, write = roots
        tool = ReadFileTool()
        result = await tool.execute(
            {"path": "/etc/passwd", "_call_id": "c1"}, ctx(primary, read, write)
        )
        assert not result.ok
        assert result.error_code == "path_denied"


class TestWriteToolsWithRoots:
    @pytest.mark.anyio
    async def test_write_file_in_write_root(self, roots):
        primary, read, write = roots
        tool = WriteFileTool()
        result = await tool.execute(
            {"path": str(write / "new.py"), "content": "Z = 3\n", "_call_id": "c1"},
            ctx(primary, read, write),
        )
        assert result.ok
        assert (write / "new.py").read_text() == "Z = 3\n"

    @pytest.mark.anyio
    async def test_write_to_read_root_denied(self, roots):
        # Read roots are not write roots: writing there is denied.
        primary, read, write = roots
        tool = WriteFileTool()
        result = await tool.execute(
            {"path": str(read / "new.py"), "content": "Z\n", "_call_id": "c1"},
            ctx(primary, read, write),
        )
        assert not result.ok
        assert result.error_code == "path_denied"
        assert not (read / "new.py").exists()

    @pytest.mark.anyio
    async def test_denylist_applies_inside_write_root(self, roots):
        # H-07: the deny list still applies below a write root.
        primary, read, write = roots
        tool = WriteFileTool()
        result = await tool.execute(
            {
                "path": str(write / ".git" / "hooks" / "post-commit"),
                "content": "#!/bin/sh\n",
                "create_parents": True,
                "_call_id": "c1",
            },
            ctx(primary, read, write),
        )
        assert not result.ok
        assert result.error_code == "path_denied"

    @pytest.mark.anyio
    async def test_edit_file_in_write_root(self, roots):
        primary, read, write = roots
        tool = EditFileTool()
        result = await tool.execute(
            {
                "path": str(write / "out.py"),
                "old_text": "Y = 2",
                "new_text": "Y = 3",
                "_call_id": "c1",
            },
            ctx(primary, read, write),
        )
        assert result.ok
        assert (write / "out.py").read_text() == "Y = 3\n"

    @pytest.mark.anyio
    async def test_apply_patch_base_in_write_root(self, roots):
        primary, read, write = roots
        tool = ApplyPatchTool()
        patch = (
            "--- a/out.py\n+++ b/out.py\n"
            "@@ -1 +1 @@\n"
            "-Y = 2\n"
            "+Y = 3\n"
        )
        result = await tool.execute(
            {"path": str(write), "patch": patch, "_call_id": "c1"},
            ctx(primary, read, write),
        )
        assert result.ok
        assert (write / "out.py").read_text() == "Y = 3\n"

    @pytest.mark.anyio
    async def test_apply_patch_targets_stay_relative(self, roots):
        # §6.3 step 7: patch target paths inside the diff remain relative-only.
        primary, read, write = roots
        tool = ApplyPatchTool()
        patch = (
            "--- a//etc/passwd\n+++ b//etc/passwd\n"
            "@@ -1 +1 @@\n"
            "-root:x:0:0\n"
            "+root:x:0:0\n"
        )
        result = await tool.execute(
            {"path": str(write), "patch": patch, "_call_id": "c1"},
            ctx(primary, read, write),
        )
        assert not result.ok
        assert result.error_code == "patch_error"


class TestApprovalLabel:
    @pytest.mark.anyio
    async def test_write_root_target_is_labelled(self, roots):
        primary, read, write = roots
        tool = WriteFileTool()
        preview = await tool.preview_change(
            {"path": str(write / "out.py"), "content": "Z = 3\n"},
            ctx(primary, read, write),
        )
        assert preview is not None
        assert preview.startswith("[write root] ")

    @pytest.mark.anyio
    async def test_primary_workspace_target_is_not_labelled(self, roots):
        primary, read, write = roots
        tool = WriteFileTool()
        preview = await tool.preview_change(
            {"path": "main.py", "content": "print('hi')\n"},
            ctx(primary, read, write),
        )
        assert preview is not None
        assert not preview.startswith("[write root] ")