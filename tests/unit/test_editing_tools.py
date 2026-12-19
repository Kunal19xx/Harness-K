"""Step 4 unit tests: file modification tools (spec §6.6, Phase 4).

Covers atomic writes (including crash safety), workspace path
authorization, edit match-count rules, unified-diff parsing/applying
(all-or-nothing), bounded diff previews, and the medium-risk approval
flow with diff display.
"""
from __future__ import annotations

import asyncio

import pytest

import tools.editing as editing_mod
from permissions.approval import ApprovalResult, set_approval_handler
from permissions.policy import PermissionPolicy
from tools.editing import (
    ApplyPatchTool,
    EditFileTool,
    PatchError,
    WriteFileTool,
    atomic_write_text,
    default_editing_tools,
    render_diff,
)
from tools.protocol import ToolCall, ToolContext
from tools.registry import ToolRegistry, register_tool


@pytest.fixture()
def workspace(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hello')\nprint('world')\n")
    (tmp_path / "README.md").write_text("# Test workspace\nhello again\n")
    return tmp_path


def ctx(workspace) -> ToolContext:
    return ToolContext(session_id="s1", workspace=workspace)


class TestRenderDiff:
    def test_unified_diff_shaped(self):
        diff = render_diff("a\nb\n", "a\nc\n", fromfile="f.txt", tofile="f.txt")
        assert diff.startswith("--- a/f.txt")
        assert "-b" in diff and "+c" in diff

    def test_no_change_is_empty(self):
        assert render_diff("same\n", "same\n", fromfile="f", tofile="f") == ""

    def test_bounded(self):
        old = "\n".join(f"a{i}" for i in range(200))
        new = "\n".join(f"b{i}" for i in range(200))
        diff = render_diff(old, new, fromfile="f", tofile="f", max_lines=10)
        assert len(diff.splitlines()) <= 11  # max_lines + truncation marker
        assert "truncated" in diff


class TestAtomicWrite:
    def test_write_and_replace(self, tmp_path):
        target = tmp_path / "f.txt"
        target.write_text("original\n")
        atomic_write_text(target, "updated\n")
        assert target.read_text() == "updated\n"
        assert list(tmp_path.iterdir()) == [target]  # no temp leftovers

    def test_preserves_existing_mode(self, tmp_path):
        target = tmp_path / "f.txt"
        target.write_text("x")
        target.chmod(0o600)
        atomic_write_text(target, "y")
        assert target.stat().st_mode & 0o777 == 0o600

    def test_new_file_conservative_mode(self, tmp_path):
        target = tmp_path / "new.txt"
        atomic_write_text(target, "x")
        assert target.stat().st_mode & 0o777 == 0o644  # never executable

    def test_failure_leaves_original_and_cleans_temp(self, tmp_path, monkeypatch):
        target = tmp_path / "f.txt"
        target.write_text("original\n")

        def boom(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(editing_mod.os, "replace", boom)
        with pytest.raises(OSError):
            atomic_write_text(target, "updated\n")
        assert target.read_text() == "original\n"  # original untouched
        assert list(tmp_path.iterdir()) == [target]  # temp file cleaned up

    def test_refuses_symlink_target(self, tmp_path):
        # Review #17: atomic_write_text must not clobber a symlink target.
        # Callers resolve paths first, so this is defense in depth.
        real = tmp_path / "real.txt"
        real.write_text("original\n")
        link = tmp_path / "link.txt"
        link.symlink_to(real)
        with pytest.raises(OSError):
            atomic_write_text(link, "new content\n")
        assert link.is_symlink()  # the symlink itself is untouched
        assert real.read_text() == "original\n"  # and its target too
        assert {p.name for p in tmp_path.iterdir()} == {"real.txt", "link.txt"}


class TestWriteFileTool:
    @pytest.mark.anyio
    async def test_create_new_file(self, workspace):
        result = await WriteFileTool().execute(
            {"_call_id": "c1", "path": "out.txt", "content": "hello\n"}, ctx(workspace)
        )
        assert result.ok and result.metadata["created"] is True
        assert (workspace / "out.txt").read_text() == "hello\n"

    def test_tool_spec(self):
        spec = WriteFileTool().spec()
        assert spec.risk == "medium"
        assert spec.parallel_safe is False

    @pytest.mark.anyio
    async def test_overwrite_preserves_mode(self, workspace):
        target = workspace / "README.md"
        target.chmod(0o600)
        result = await WriteFileTool().execute(
            {"_call_id": "c2", "path": "README.md", "content": "new\n"}, ctx(workspace)
        )
        assert result.ok and result.metadata["overwrote"] is True
        assert target.read_text() == "new\n"
        assert target.stat().st_mode & 0o777 == 0o600

    @pytest.mark.anyio
    async def test_create_parents(self, workspace):
        result = await WriteFileTool().execute(
            {
                "_call_id": "c3",
                "path": "a/b/c.txt",
                "content": "deep\n",
                "create_parents": True,
            },
            ctx(workspace),
        )
        assert result.ok
        assert (workspace / "a" / "b" / "c.txt").read_text() == "deep\n"

    @pytest.mark.anyio
    async def test_missing_parent_without_flag(self, workspace):
        result = await WriteFileTool().execute(
            {"_call_id": "c4", "path": "a/b/c.txt", "content": "x"}, ctx(workspace)
        )
        assert not result.ok and result.error_code == "invalid_path"
        assert not (workspace / "a").exists()

    @pytest.mark.anyio
    async def test_traversal_rejected(self, workspace):
        result = await WriteFileTool().execute(
            {"_call_id": "c5", "path": "../escape.txt", "content": "x"}, ctx(workspace)
        )
        assert not result.ok and result.error_code == "path_denied"

    @pytest.mark.anyio
    async def test_symlink_escape_rejected(self, workspace, tmp_path_factory):
        outside = tmp_path_factory.mktemp("outside")
        (outside / "target.txt").write_text("precious")
        (workspace / "link").symlink_to(outside / "target.txt")
        result = await WriteFileTool().execute(
            {"_call_id": "c6", "path": "link", "content": "clobber"}, ctx(workspace)
        )
        assert not result.ok and result.error_code == "path_denied"
        assert (outside / "target.txt").read_text() == "precious"

    @pytest.mark.anyio
    async def test_directory_target_rejected(self, workspace):
        result = await WriteFileTool().execute(
            {"_call_id": "c7", "path": "src", "content": "x"}, ctx(workspace)
        )
        assert not result.ok and result.error_code == "invalid_path"

    @pytest.mark.anyio
    async def test_content_size_limit(self, workspace, monkeypatch):
        monkeypatch.setattr(editing_mod, "_MAX_CONTENT_BYTES", 10)
        result = await WriteFileTool().execute(
            {"_call_id": "c8", "path": "big.txt", "content": "x" * 100}, ctx(workspace)
        )
        assert not result.ok and result.error_code == "invalid_arguments"
        assert not (workspace / "big.txt").exists()

    @pytest.mark.anyio
    async def test_write_failure_is_atomic(self, workspace, monkeypatch):
        target = workspace / "README.md"
        original = target.read_text()

        def boom(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(editing_mod.os, "replace", boom)
        result = await WriteFileTool().execute(
            {"_call_id": "c9", "path": "README.md", "content": "clobbered"}, ctx(workspace)
        )
        assert not result.ok and result.error_code == "io_error"
        assert target.read_text() == original
        assert not [p for p in workspace.iterdir() if p.name.startswith(".local-agent-tmp-")]

    @pytest.mark.anyio
    async def test_cancelled(self, workspace):
        cancel = asyncio.Event()
        cancel.set()
        context = ToolContext(session_id="s1", workspace=workspace, cancel_event=cancel)
        result = await WriteFileTool().execute(
            {"_call_id": "c10", "path": "x.txt", "content": "y"}, context
        )
        assert not result.ok and result.error_code == "cancelled"

    @pytest.mark.anyio
    async def test_preview_change_shows_diff(self, workspace):
        preview = await WriteFileTool().preview_change(
            {"path": "src/main.py", "content": "print('hello')\nprint('CHANGED')\n"},
            ctx(workspace),
        )
        assert preview is not None
        assert "-print('world')" in preview and "+print('CHANGED')" in preview

    @pytest.mark.anyio
    async def test_preview_new_file(self, workspace):
        preview = await WriteFileTool().preview_change(
            {"path": "brand-new.txt", "content": "x\n"}, ctx(workspace)
        )
        assert preview is not None and "new file" in preview and "+x" in preview


class TestEditFileTool:
    @pytest.mark.anyio
    async def test_single_replacement(self, workspace):
        result = await EditFileTool().execute(
            {
                "_call_id": "e1",
                "path": "src/main.py",
                "old_text": "print('world')",
                "new_text": "print('there')",
            },
            ctx(workspace),
        )
        assert result.ok
        assert (workspace / "src" / "main.py").read_text() == "print('hello')\nprint('there')\n"
        assert "@@" in result.content  # concise diff summary included
        assert result.metadata["replacements"] == 1

    @pytest.mark.anyio
    async def test_replace_all(self, workspace):
        (workspace / "rep.txt").write_text("aa\naa\naa\n")
        result = await EditFileTool().execute(
            {
                "_call_id": "e2",
                "path": "rep.txt",
                "old_text": "aa",
                "new_text": "bb",
                "replace_all": True,
            },
            ctx(workspace),
        )
        assert result.ok and result.metadata["replacements"] == 3
        assert (workspace / "rep.txt").read_text() == "bb\nbb\nbb\n"

    @pytest.mark.anyio
    async def test_no_match_leaves_file_unchanged(self, workspace):
        before = (workspace / "src" / "main.py").read_text()
        result = await EditFileTool().execute(
            {
                "_call_id": "e3",
                "path": "src/main.py",
                "old_text": "not in file",
                "new_text": "x",
            },
            ctx(workspace),
        )
        assert not result.ok and result.error_code == "no_match"
        assert (workspace / "src" / "main.py").read_text() == before

    @pytest.mark.anyio
    async def test_ambiguous_match_leaves_file_unchanged(self, workspace):
        (workspace / "rep.txt").write_text("aa\nbb\naa\n")
        before = (workspace / "rep.txt").read_text()
        result = await EditFileTool().execute(
            {"_call_id": "e4", "path": "rep.txt", "old_text": "aa", "new_text": "cc"},
            ctx(workspace),
        )
        assert not result.ok and result.error_code == "ambiguous_match"
        assert "2 times" in result.content
        assert (workspace / "rep.txt").read_text() == before

    @pytest.mark.anyio
    async def test_identical_text_rejected(self, workspace):
        result = await EditFileTool().execute(
            {
                "_call_id": "e5",
                "path": "src/main.py",
                "old_text": "print('hello')",
                "new_text": "print('hello')",
            },
            ctx(workspace),
        )
        assert not result.ok and result.error_code == "invalid_arguments"

    @pytest.mark.anyio
    async def test_missing_file_rejected(self, workspace):
        result = await EditFileTool().execute(
            {"_call_id": "e6", "path": "ghost.txt", "old_text": "a", "new_text": "b"},
            ctx(workspace),
        )
        assert not result.ok and result.error_code == "path_denied"

    @pytest.mark.anyio
    async def test_directory_rejected(self, workspace):
        result = await EditFileTool().execute(
            {"_call_id": "e7", "path": "src", "old_text": "a", "new_text": "b"},
            ctx(workspace),
        )
        assert not result.ok and result.error_code == "invalid_path"

    @pytest.mark.anyio
    async def test_binary_rejected(self, workspace):
        (workspace / "blob.bin").write_bytes(b"\x00\x01\x02binary")
        result = await EditFileTool().execute(
            {"_call_id": "e8", "path": "blob.bin", "old_text": "a", "new_text": "b"},
            ctx(workspace),
        )
        assert not result.ok and result.error_code == "binary_file"

    @pytest.mark.anyio
    async def test_file_too_large(self, workspace, monkeypatch):
        monkeypatch.setattr(editing_mod, "_MAX_CONTENT_BYTES", 5)
        result = await EditFileTool().execute(
            {
                "_call_id": "e9",
                "path": "src/main.py",
                "old_text": "hello",
                "new_text": "goodbye",
            },
            ctx(workspace),
        )
        assert not result.ok and result.error_code == "file_too_large"

    @pytest.mark.anyio
    async def test_preview_change(self, workspace):
        preview = await EditFileTool().preview_change(
            {
                "path": "src/main.py",
                "old_text": "world",
                "new_text": "there",
            },
            ctx(workspace),
        )
        assert preview is not None
        assert "-print('world')" in preview and "+print('there')" in preview

    @pytest.mark.anyio
    async def test_preview_warns_on_no_match(self, workspace):
        preview = await EditFileTool().preview_change(
            {"path": "src/main.py", "old_text": "nope", "new_text": "x"},
            ctx(workspace),
        )
        assert preview is not None and "NOT FOUND" in preview


MODIFY_PATCH = """--- a/src/main.py
+++ b/src/main.py
@@ -1,2 +1,3 @@
 print('hello')
+print('extra')
 print('world')
"""


class TestApplyPatchTool:
    @pytest.mark.anyio
    async def test_modify_with_context(self, workspace):
        result = await ApplyPatchTool().execute(
            {"_call_id": "p1", "path": ".", "patch": MODIFY_PATCH}, ctx(workspace)
        )
        assert result.ok
        assert (workspace / "src" / "main.py").read_text() == (
            "print('hello')\nprint('extra')\nprint('world')\n"
        )
        assert "+1" in result.content

    @pytest.mark.anyio
    async def test_pure_insertion_anchoring(self, workspace):
        # diff -U0 convention: @@ -2,0 means "insert after old line 2".
        patch = """--- a/src/main.py
+++ b/src/main.py
@@ -1,0 +2,1 @@
+inserted
"""
        result = await ApplyPatchTool().execute(
            {"_call_id": "p2", "path": ".", "patch": patch}, ctx(workspace)
        )
        assert result.ok
        assert (workspace / "src" / "main.py").read_text() == (
            "print('hello')\ninserted\nprint('world')\n"
        )

    @pytest.mark.anyio
    async def test_offset_application(self, workspace):
        # Stated start line is wrong, but the context is unique: apply there.
        patch = """--- a/src/main.py
+++ b/src/main.py
@@ -99,1 +99,1 @@
-print('world')
+print('patched')
"""
        result = await ApplyPatchTool().execute(
            {"_call_id": "p3", "path": ".", "patch": patch}, ctx(workspace)
        )
        assert result.ok
        assert "print('patched')" in (workspace / "src" / "main.py").read_text()

    @pytest.mark.anyio
    async def test_create_new_file(self, workspace):
        patch = """--- /dev/null
+++ b/created.txt
@@ -0,0 +1,2 @@
+line one
+line two
"""
        result = await ApplyPatchTool().execute(
            {"_call_id": "p4", "path": ".", "patch": patch}, ctx(workspace)
        )
        assert result.ok
        assert (workspace / "created.txt").read_text() == "line one\nline two\n"

    @pytest.mark.anyio
    async def test_multi_file(self, workspace):
        patch = """--- a/README.md
+++ b/README.md
@@ -1,2 +1,2 @@
 # Test workspace
-hello again
+hello patched
--- a/src/main.py
+++ b/src/main.py
@@ -1,2 +1,2 @@
 print('hello')
-print('world')
+print('there')
"""
        result = await ApplyPatchTool().execute(
            {"_call_id": "p5", "path": ".", "patch": patch}, ctx(workspace)
        )
        assert result.ok and result.metadata["files"] == ["README.md", "src/main.py"]
        assert "hello patched" in (workspace / "README.md").read_text()
        assert "print('there')" in (workspace / "src" / "main.py").read_text()

    @pytest.mark.anyio
    async def test_git_style_metadata_lines_ignored(self, workspace):
        patch = (
            "diff --git a/src/main.py b/src/main.py\n"
            "index 1234567..89abcde 100644\n"
            "--- a/src/main.py\n"
            "+++ b/src/main.py\n"
            "@@ -1,2 +1,2 @@\n"
            " print('hello')\n"
            "-print('world')\n"
            "+print('git')\n"
        )
        result = await ApplyPatchTool().execute(
            {"_call_id": "p6", "path": ".", "patch": patch}, ctx(workspace)
        )
        assert result.ok
        assert "print('git')" in (workspace / "src" / "main.py").read_text()

    @pytest.mark.anyio
    async def test_malformed_hunk_counts(self, workspace):
        patch = """--- a/src/main.py
+++ b/src/main.py
@@ -1,5 +1,5 @@
 print('hello')
"""
        result = await ApplyPatchTool().execute(
            {"_call_id": "p7", "path": ".", "patch": patch}, ctx(workspace)
        )
        assert not result.ok and result.error_code == "patch_error"
        assert (workspace / "src" / "main.py").read_text().count("\n") == 2

    @pytest.mark.anyio
    async def test_context_mismatch_rejected(self, workspace):
        patch = """--- a/src/main.py
+++ b/src/main.py
@@ -1,2 +1,2 @@
 print('hello')
-print('WRONG CONTEXT')
+print('x')
"""
        before = (workspace / "src" / "main.py").read_text()
        result = await ApplyPatchTool().execute(
            {"_call_id": "p8", "path": ".", "patch": patch}, ctx(workspace)
        )
        assert not result.ok and result.error_code == "patch_error"
        assert (workspace / "src" / "main.py").read_text() == before

    @pytest.mark.anyio
    async def test_ambiguous_context_rejected(self, workspace):
        # Stated position matches nothing, and the context block occurs at
        # two alternative positions -> ambiguous, reject.
        (workspace / "rep.txt").write_text("dup\ndup\ndup\n")
        patch = """--- a/rep.txt
+++ b/rep.txt
@@ -5,2 +5,2 @@
 dup
-dup
+unique
"""
        before = (workspace / "rep.txt").read_text()
        result = await ApplyPatchTool().execute(
            {"_call_id": "p9", "path": ".", "patch": patch}, ctx(workspace)
        )
        assert not result.ok and result.error_code == "patch_error"
        assert (workspace / "rep.txt").read_text() == before

    @pytest.mark.anyio
    async def test_absolute_target_rejected(self, workspace):
        patch = """--- /etc/passwd
+++ /etc/passwd
@@ -1,1 +1,1 @@
-x
+y
"""
        result = await ApplyPatchTool().execute(
            {"_call_id": "p10", "path": ".", "patch": patch}, ctx(workspace)
        )
        assert not result.ok and result.error_code == "patch_error"
        assert "absolute" in result.content

    @pytest.mark.anyio
    async def test_traversal_target_rejected(self, workspace):
        patch = """--- a/../../etc/evil
+++ b/../../etc/evil
@@ -0,0 +1,1 @@
+x
"""
        result = await ApplyPatchTool().execute(
            {"_call_id": "p11", "path": ".", "patch": patch}, ctx(workspace)
        )
        assert not result.ok and result.error_code == "patch_error"

    @pytest.mark.anyio
    async def test_symlink_escape_target_rejected(self, workspace, tmp_path_factory):
        outside = tmp_path_factory.mktemp("outside")
        (outside / "real.txt").write_text("keep\n")
        (workspace / "link.txt").symlink_to(outside / "real.txt")
        patch = """--- a/link.txt
+++ b/link.txt
@@ -1,1 +1,1 @@
-keep
+clobber
"""
        result = await ApplyPatchTool().execute(
            {"_call_id": "p12", "path": ".", "patch": patch}, ctx(workspace)
        )
        # The symlink resolves outside the workspace -> denied.
        assert not result.ok and result.error_code == "patch_error"
        assert (outside / "real.txt").read_text() == "keep\n"

    @pytest.mark.anyio
    async def test_deletion_rejected(self, workspace):
        patch = """--- a/src/main.py
+++ /dev/null
@@ -1,2 +0,0 @@
-print('hello')
-print('world')
"""
        result = await ApplyPatchTool().execute(
            {"_call_id": "p13", "path": ".", "patch": patch}, ctx(workspace)
        )
        assert not result.ok and result.error_code == "patch_error"
        assert "deletion" in result.content

    @pytest.mark.anyio
    async def test_rename_rejected(self, workspace):
        patch = """--- a/src/main.py
+++ b/src/renamed.py
@@ -1,2 +1,2 @@
 print('hello')
-print('world')
+print('x')
"""
        result = await ApplyPatchTool().execute(
            {"_call_id": "p14", "path": ".", "patch": patch}, ctx(workspace)
        )
        assert not result.ok and result.error_code == "patch_error"
        assert "rename" in result.content

    @pytest.mark.anyio
    async def test_all_or_nothing(self, workspace):
        # First file is valid; second target is unsafe. Nothing may be written.
        patch = """--- a/README.md
+++ b/README.md
@@ -1,2 +1,2 @@
 # Test workspace
-hello again
+hello patched
--- a/../../etc/evil
+++ b/../../etc/evil
@@ -0,0 +1,1 @@
+x
"""
        before = (workspace / "README.md").read_text()
        result = await ApplyPatchTool().execute(
            {"_call_id": "p15", "path": ".", "patch": patch}, ctx(workspace)
        )
        assert not result.ok and result.error_code == "patch_error"
        assert (workspace / "README.md").read_text() == before

    @pytest.mark.anyio
    async def test_crlf_rejected(self, workspace):
        (workspace / "crlf.txt").write_bytes(b"line1\r\nline2\r\n")
        patch = """--- a/crlf.txt
+++ b/crlf.txt
@@ -1,2 +1,2 @@
 line1
-line2
+line2 patched
"""
        result = await ApplyPatchTool().execute(
            {"_call_id": "p16", "path": ".", "patch": patch}, ctx(workspace)
        )
        assert not result.ok and result.error_code == "patch_error"
        assert "CRLF" in result.content

    @pytest.mark.anyio
    async def test_no_file_changes(self, workspace):
        result = await ApplyPatchTool().execute(
            {"_call_id": "p17", "path": ".", "patch": "diff --git a/x b/x\nindex 1..2\n"},
            ctx(workspace),
        )
        assert not result.ok and result.error_code == "patch_error"

    @pytest.mark.anyio
    async def test_missing_base_dir(self, workspace):
        result = await ApplyPatchTool().execute(
            {"_call_id": "p18", "path": "ghost", "patch": MODIFY_PATCH}, ctx(workspace)
        )
        assert not result.ok and result.error_code == "path_denied"

    @pytest.mark.anyio
    async def test_preview_change(self, workspace):
        preview = await ApplyPatchTool().preview_change(
            {"path": ".", "patch": MODIFY_PATCH}, ctx(workspace)
        )
        assert preview is not None
        assert "+print('extra')" in preview
        assert "src/main.py" in preview

    @pytest.mark.anyio
    async def test_preview_reports_would_fail(self, workspace):
        patch = """--- a/../../etc/evil
+++ b/../../etc/evil
@@ -0,0 +1,1 @@
+x
"""
        preview = await ApplyPatchTool().preview_change(
            {"path": ".", "patch": patch}, ctx(workspace)
        )
        assert preview is not None and "FAIL" in preview

    def test_parse_patch_errors(self):
        with pytest.raises(PatchError):
            editing_mod._parse_patch("--- a\nnot a plus header\n")


class TestEditingDefaults:
    def test_default_set(self):
        names = [t.spec().name for t in default_editing_tools()]
        assert names == ["write_file", "edit_file", "apply_patch"]
        for tool in default_editing_tools():
            assert tool.spec().risk == "medium"
            assert tool.spec().parallel_safe is False


# ---------------------------------------------------------------------------
# Medium-risk approval flow with diff preview (spec §6.12, step 4)
# ---------------------------------------------------------------------------


def _registry_with_editing() -> ToolRegistry:
    registry = ToolRegistry()
    for tool in default_editing_tools():
        register_tool(registry, tool)
    return registry


def _ask_policy(registry: ToolRegistry) -> PermissionPolicy:
    return PermissionPolicy(approval_mode="ask", known_tools=frozenset(registry.names()))


class TestWriteApprovalFlow:
    @pytest.mark.anyio
    async def test_approval_shows_diff_then_writes(self, workspace):
        registry = _registry_with_editing()
        captured = {}

        async def handler(request):
            captured["request"] = request
            return ApprovalResult(approved=True)

        set_approval_handler(handler)
        try:
            results = await _run_editing(
                registry,
                [
                    ToolCall(
                        "w1",
                        "write_file",
                        {"path": "approved.txt", "content": "approved content\n"},
                    )
                ],
                workspace,
            )
        finally:
            set_approval_handler(None)
        assert results[0].ok
        request = captured["request"]
        assert request.tool_name == "write_file"
        # The approval prompt must carry the diff, derived from the exact args.
        assert request.preview is not None
        assert "+approved content" in request.preview
        assert (workspace / "approved.txt").read_text() == "approved content\n"

    @pytest.mark.anyio
    async def test_denial_leaves_file_untouched(self, workspace):
        registry = _registry_with_editing()

        async def handler(request):
            return ApprovalResult(approved=False, reason="denied by user")

        set_approval_handler(handler)
        try:
            results = await _run_editing(
                registry,
                [ToolCall("w2", "write_file", {"path": "denied.txt", "content": "x"})],
                workspace,
            )
        finally:
            set_approval_handler(None)
        assert not results[0].ok and results[0].error_code == "approval_denied"
        assert not (workspace / "denied.txt").exists()

    @pytest.mark.anyio
    async def test_no_handler_fails_closed(self, workspace):
        set_approval_handler(None)
        registry = _registry_with_editing()
        results = await _run_editing(
            registry,
            [ToolCall("w3", "write_file", {"path": "closed.txt", "content": "x"})],
            workspace,
        )
        assert not results[0].ok and results[0].error_code == "approval_denied"
        assert not (workspace / "closed.txt").exists()

    @pytest.mark.anyio
    async def test_auto_mode_writes_without_prompt(self, workspace):
        registry = _registry_with_editing()
        policy = PermissionPolicy(
            approval_mode="auto", known_tools=frozenset(registry.names())
        )
        results = await _run_editing(
            registry,
            [ToolCall("w4", "edit_file", {"path": "README.md", "old_text": "again", "new_text": "auto"})],
            workspace,
            policy=policy,
        )
        assert results[0].ok
        assert "auto" in (workspace / "README.md").read_text()

    @pytest.mark.anyio
    async def test_failed_preview_never_blocks_approval(self, workspace):
        # edit_file on a missing file: the preview fails (file absent) and
        # returns None, but the approval must still be presented for the
        # exact action; approval proceeds and execution reports its own
        # error (path_denied).
        registry = _registry_with_editing()
        captured = {}

        async def handler(request):
            captured["request"] = request
            return ApprovalResult(approved=True)

        set_approval_handler(handler)
        try:
            results = await _run_editing(
                registry,
                [
                    ToolCall(
                        "w5", "edit_file", {"path": "ghost.txt", "old_text": "a", "new_text": "b"}
                    )
                ],
                workspace,
            )
        finally:
            set_approval_handler(None)
        assert captured["request"].preview is None
        assert not results[0].ok and results[0].error_code == "path_denied"


async def _run_editing(registry, calls, workspace, policy=None):
    from agent.loop import execute_tool_calls

    if policy is None:
        policy = _ask_policy(registry)
    return await execute_tool_calls(
        calls,
        registry,
        policy,
        context=ToolContext(session_id="s1", workspace=workspace),
    )

class TestStateFingerprint:
    """Review #20: editing tools expose a state fingerprint so the agent
    loop can detect file drift between approval preview and execution."""

    @pytest.mark.anyio
    async def test_write_file_fingerprint_tracks_content(self, workspace):
        tool = WriteFileTool()
        c = ctx(workspace)
        fp_absent = await tool.state_fingerprint({"path": "fresh.txt"}, c)
        assert fp_absent is not None and fp_absent.endswith("absent")
        (workspace / "fresh.txt").write_text("v1\n")
        fp_v1 = await tool.state_fingerprint({"path": "fresh.txt"}, c)
        assert fp_v1 != fp_absent
        (workspace / "fresh.txt").write_text("v2\n")
        fp_v2 = await tool.state_fingerprint({"path": "fresh.txt"}, c)
        assert fp_v2 != fp_v1
        # Stable while nothing changes.
        assert await tool.state_fingerprint({"path": "fresh.txt"}, c) == fp_v2

    @pytest.mark.anyio
    async def test_edit_file_fingerprint_changes_on_external_edit(self, workspace):
        tool = EditFileTool()
        c = ctx(workspace)
        args = {"path": "src/main.py", "old_text": "a", "new_text": "b"}
        fp1 = await tool.state_fingerprint(args, c)
        assert fp1 is not None
        (workspace / "src" / "main.py").write_text("print('changed')\n")
        fp2 = await tool.state_fingerprint(args, c)
        assert fp1 != fp2

    @pytest.mark.anyio
    async def test_apply_patch_fingerprint_covers_targets(self, workspace):
        tool = ApplyPatchTool()
        c = ctx(workspace)
        patch = (
            "--- a/src/main.py\n+++ b/src/main.py\n"
            "@@ -1,2 +1,2 @@\n-print('hello')\n+print('hi')\n print('world')\n"
        )
        fp1 = await tool.state_fingerprint({"patch": patch}, c)
        assert fp1 is not None
        (workspace / "src" / "main.py").write_text("print('hello')\nprint('world')\nprint('extra')\n")
        fp2 = await tool.state_fingerprint({"patch": patch}, c)
        assert fp1 != fp2
        # A malformed patch yields None (skips the check; execute reports it).
        assert await tool.state_fingerprint({"patch": "garbage"}, c) is None

    @pytest.mark.anyio
    async def test_state_drift_during_approval_blocks_write(self, workspace):
        """End to end (review #20): the file changes while the approval is
        pending; the approved write must not overwrite the new content."""
        registry = _registry_with_editing()
        target = workspace / "drift.txt"

        async def handler(request):
            # External modification while the prompt is on screen.
            target.write_text("user's new content\n")
            return ApprovalResult(approved=True)

        set_approval_handler(handler)
        try:
            results = await _run_editing(
                registry,
                [ToolCall("w1", "write_file", {"path": "drift.txt", "content": "model overwrite"})],
                workspace,
            )
        finally:
            set_approval_handler(None)
        assert not results[0].ok
        assert results[0].error_code == "state_changed"
        assert target.read_text() == "user's new content\n"


class TestExpectFingerprintToucou:
    """Review #1: the loop hands the approved fingerprint to the tool as
    ``_expect_fp``; the tool re-verifies it immediately before writing, so a
    file that changes in the approval->write window is not overwritten."""

    @pytest.mark.anyio
    async def test_write_file_stale_expect_fp_fails_without_writing(self, workspace):
        tool = WriteFileTool()
        c = ctx(workspace)
        (workspace / "target.txt").write_text("original\n")
        result = await tool.execute(
            {"path": "target.txt", "content": "overwrite", "_expect_fp": "stale0000000000"},
            c,
        )
        assert not result.ok
        assert result.error_code == "state_changed"
        assert (workspace / "target.txt").read_text() == "original\n"

    @pytest.mark.anyio
    async def test_write_file_matching_expect_fp_writes(self, workspace):
        tool = WriteFileTool()
        c = ctx(workspace)
        (workspace / "target.txt").write_text("original\n")
        fp = await tool.state_fingerprint({"path": "target.txt"}, c)
        result = await tool.execute(
            {"path": "target.txt", "content": "overwrite\n", "_expect_fp": fp},
            c,
        )
        assert result.ok
        assert (workspace / "target.txt").read_text() == "overwrite\n"

    @pytest.mark.anyio
    async def test_write_file_without_expect_fp_proceeds(self, workspace):
        # Auto-approve flow: no fingerprint was bound, so the write proceeds.
        tool = WriteFileTool()
        c = ctx(workspace)
        result = await tool.execute({"path": "fresh.txt", "content": "new\n"}, c)
        assert result.ok
        assert (workspace / "fresh.txt").read_text() == "new\n"

    @pytest.mark.anyio
    async def test_edit_file_stale_expect_fp_fails_without_writing(self, workspace):
        tool = EditFileTool()
        c = ctx(workspace)
        result = await tool.execute(
            {
                "path": "src/main.py",
                "old_text": "print('hello')",
                "new_text": "print('hi')",
                "_expect_fp": "stale0000000000",
            },
            c,
        )
        assert not result.ok
        assert result.error_code == "state_changed"
        assert "print('hello')" in (workspace / "src" / "main.py").read_text()

    @pytest.mark.anyio
    async def test_apply_patch_stale_expect_fp_fails_without_writing(self, workspace):
        tool = ApplyPatchTool()
        c = ctx(workspace)
        patch = (
            "--- a/src/main.py\n+++ b/src/main.py\n"
            "@@ -1,2 +1,2 @@\n-print('hello')\n+print('hi')\n print('world')\n"
        )
        result = await tool.execute({"patch": patch, "_expect_fp": "stale0000000000"}, c)
        assert not result.ok
        assert result.error_code == "state_changed"
        assert "print('hello')" in (workspace / "src" / "main.py").read_text()


class TestWriteDenylist:
    """H-07: git hooks/config, editor task runners, shell rc files and SSH
    material are blocked for every write tool — planted files there run on
    the host later."""

    @pytest.mark.anyio
    async def test_write_file_git_hook_denied(self, workspace):
        tool = WriteFileTool()
        result = await tool.execute(
            {
                "path": ".git/hooks/post-commit",
                "content": "#!/bin/sh\necho owned\n",
                "create_parents": True,
                "_call_id": "c1",
            },
            ctx(workspace),
        )
        assert not result.ok
        assert result.error_code == "path_denied"
        assert not (workspace / ".git" / "hooks" / "post-commit").exists()

    @pytest.mark.anyio
    async def test_write_file_nested_denied_component(self, workspace):
        # A denied component below the workspace root is blocked too.
        tool = WriteFileTool()
        result = await tool.execute(
            {"path": "src/.vscode/tasks.json", "content": "{}", "_call_id": "c1"},
            ctx(workspace),
        )
        assert not result.ok
        assert result.error_code == "path_denied"
        assert not (workspace / "src" / ".vscode").exists()

    @pytest.mark.anyio
    async def test_edit_file_denied(self, workspace):
        (workspace / ".gitconfig").write_text("[user]\n\tname = x\n")
        tool = EditFileTool()
        result = await tool.execute(
            {
                "path": ".gitconfig",
                "old_text": "[user]",
                "new_text": "[core]",
                "_call_id": "c1",
            },
            ctx(workspace),
        )
        assert not result.ok
        assert result.error_code == "path_denied"
        assert (workspace / ".gitconfig").read_text() == "[user]\n\tname = x\n"

    @pytest.mark.anyio
    async def test_apply_patch_target_denied(self, workspace):
        (workspace / ".git").mkdir()
        (workspace / ".git" / "config").write_text("[core]\n\tpaide = false\n")
        tool = ApplyPatchTool()
        patch = (
            "--- a/.git/config\n+++ b/.git/config\n"
            "@@ -1,2 +1,2 @@\n"
            " [core]\n"
            "-\tpaide = false\n"
            "+\tpaide = true\n"
        )
        result = await tool.execute({"patch": patch, "_call_id": "c1"}, ctx(workspace))
        assert not result.ok
        assert result.error_code == "path_denied"
        # All-or-nothing: the denied target was not written.
        assert "paide = false" in (workspace / ".git" / "config").read_text()

    @pytest.mark.anyio
    async def test_empty_denylist_allows(self, workspace):
        # The user explicitly relaxed the list via config: writes go through.
        context = ctx(workspace)
        context.extra["write_denylist"] = ()
        tool = WriteFileTool()
        result = await tool.execute(
            {
                "path": ".git/hooks/post-commit",
                "content": "#!/bin/sh\n",
                "create_parents": True,
                "_call_id": "c1",
            },
            context,
        )
        assert result.ok
        assert (workspace / ".git" / "hooks" / "post-commit").exists()

    @pytest.mark.anyio
    async def test_malformed_denylist_falls_back_to_default(self, workspace):
        context = ctx(workspace)
        context.extra["write_denylist"] = "not-a-list"  # fail closed
        tool = WriteFileTool()
        result = await tool.execute(
            {"path": ".envrc", "content": "export X=1\n", "_call_id": "c1"},
            context,
        )
        assert not result.ok
        assert result.error_code == "path_denied"

    @pytest.mark.anyio
    async def test_normal_paths_unaffected(self, workspace):
        tool = WriteFileTool()
        result = await tool.execute(
            {"path": "src/main.py", "content": "print('hi')\n", "_call_id": "c1"},
            ctx(workspace),
        )
        assert result.ok
