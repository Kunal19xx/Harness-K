"""Step 6 unit tests: browser tools (spec §6.9).

Offline by construction: the Playwright adapter is never exercised
without the engine; tests cover the fail-closed path (no engine →
``browser_unavailable``), argument/URL validation, worker lifecycle
(injection via a fake worker), and the bounded/untrusted extraction
labeling.
"""
from __future__ import annotations

import ipaddress
from pathlib import Path
from urllib.parse import urlsplit

import pytest

import tools.browser as browser_mod
from tools import netpolicy
from tools.browser import (
    BROWSER_TOOL_NAMES,
    MAX_EXTRACT_CHARS,
    MAX_TYPE_CHARS,
    BrowserCloseTool,
    BrowserClickTool,
    BrowserExtractTool,
    BrowserOpenTool,
    BrowserTypeTool,
    BrowserUnavailableError,
    BrowserWorker,
    default_browser_tools,
    engine_available,
)
from tools.protocol import ToolContext


@pytest.fixture(autouse=True)
def no_dns(monkeypatch):
    """Keep the suite offline: hostname checks validate structure and
    literal IPs only (no getaddrinfo).  Resolution behaviour is covered
    by tests/unit/test_netpolicy.py with a faked resolver."""

    async def fast_check(url: str) -> str:
        url = netpolicy.validate_url(url)
        host = urlsplit(url).hostname or ""
        try:
            ipaddress.ip_address(host)
        except ValueError:
            return url  # pretend hostnames resolve publicly
        netpolicy._check_ip(ipaddress.ip_address(host))
        return url

    monkeypatch.setattr("tools.browser.check_destination", fast_check)


def _ctx(**extra) -> ToolContext:
    return ToolContext(
        session_id="s1", workspace=Path("."), cancel_event=None, extra=dict(extra)
    )


class FakeWorker(BrowserWorker):
    """Records calls; stands in for the Playwright adapter."""

    def __init__(self, fail: str | None = None):
        self.calls: list[tuple] = []
        self.closed = False
        self._fail = fail

    async def start(self):
        self.calls.append(("start",))

    async def open(self, url, wait_until):
        self.calls.append(("open", url, wait_until))
        if self._fail == "open":
            raise RuntimeError("boom")
        return f"opened {url}\ntitle: Fake Page\nstatus: 200"

    async def click(self, target):
        self.calls.append(("click", target))
        return f"clicked {target}"

    async def type(self, target, text):
        self.calls.append(("type", target, text))
        return f"typed into {target}"

    async def extract(self, selector, max_chars):
        self.calls.append(("extract", selector, max_chars))
        return "https://example.com/\n\npage text"

    async def close(self):
        self.closed = True
        self.calls.append(("close",))


@pytest.fixture()
def no_engine(monkeypatch):
    monkeypatch.setattr(browser_mod, "engine_available", lambda: False)


@pytest.fixture()
def fake_engine(monkeypatch):
    """Engine 'available', but PlaywrightWorker swapped for a fake so no
    browser process is ever launched in tests."""
    monkeypatch.setattr(browser_mod, "engine_available", lambda: True)
    worker = FakeWorker()
    monkeypatch.setattr(browser_mod, "PlaywrightWorker", lambda: worker)
    return worker


class TestFailClosed:
    @pytest.mark.anyio
    @pytest.mark.parametrize(
        "tool,args",
        [
            (BrowserOpenTool(), {"url": "https://example.com/"}),
            (BrowserClickTool(), {"target": "#btn"}),
            (BrowserTypeTool(), {"target": "#in", "text": "hi"}),
            (BrowserExtractTool(), {}),
        ],
    )
    async def test_actions_fail_closed_without_engine(self, no_engine, tool, args):
        result = await tool.execute({**args, "_call_id": "c1"}, _ctx())
        assert not result.ok
        assert result.error_code == "browser_unavailable"
        assert "fall back" in result.content or "disabled" in result.content

    @pytest.mark.anyio
    async def test_close_without_worker_is_ok(self):
        result = await BrowserCloseTool().execute({"_call_id": "c1"}, _ctx())
        assert result.ok
        assert "no active browser context" in result.content

    def test_engine_probe_is_cheap(self):
        # find_spec-based probe must not import or launch anything.
        assert isinstance(engine_available(), bool)


class TestBrowserOpen:
    @pytest.mark.anyio
    async def test_blocked_url_rejected_before_worker(self, fake_engine):
        result = await BrowserOpenTool().execute(
            {"url": "file:///etc/passwd", "_call_id": "c1"}, _ctx()
        )
        assert not result.ok
        assert result.error_code == "blocked_destination"
        assert fake_engine.calls == []  # worker never started

    @pytest.mark.anyio
    async def test_local_network_url_rejected(self, fake_engine):
        result = await BrowserOpenTool().execute(
            {"url": "http://127.0.0.1:8080/", "_call_id": "c1"}, _ctx()
        )
        assert result.error_code == "blocked_destination"

    @pytest.mark.anyio
    async def test_open_uses_worker_and_labels_untrusted(self, fake_engine):
        result = await BrowserOpenTool().execute(
            {"url": "https://example.com/", "_call_id": "c1"}, _ctx()
        )
        assert result.ok
        assert ("open", "https://example.com/", "domcontentloaded") in fake_engine.calls
        assert "untrusted" in result.content
        assert result.metadata["url"] == "https://example.com/"

    @pytest.mark.anyio
    async def test_invalid_wait_until(self, fake_engine):
        result = await BrowserOpenTool().execute(
            {"url": "https://example.com/", "wait_until": "never", "_call_id": "c1"}, _ctx()
        )
        assert not result.ok
        assert result.error_code == "invalid_arguments"

    @pytest.mark.anyio
    async def test_worker_created_once_and_reused(self, fake_engine):
        open_tool = BrowserOpenTool()
        context = _ctx()
        await open_tool.execute({"url": "https://example.com/a", "_call_id": "c1"}, context)
        await open_tool.execute({"url": "https://example.com/b", "_call_id": "c2"}, context)
        assert context.extra["browser_worker"] is fake_engine
        assert sum(1 for c in fake_engine.calls if c[0] == "open") == 2

    @pytest.mark.anyio
    async def test_worker_error_maps_to_io_error(self, monkeypatch):
        monkeypatch.setattr(browser_mod, "engine_available", lambda: True)

        class Failing(FakeWorker):
            async def open(self, url, wait_until):
                raise RuntimeError("crash")

        monkeypatch.setattr(browser_mod, "PlaywrightWorker", lambda: Failing())
        result = await BrowserOpenTool().execute(
            {"url": "https://example.com/", "_call_id": "c1"}, _ctx()
        )
        assert not result.ok
        assert result.error_code == "io_error"


class TestBrowserActions:
    @pytest.mark.anyio
    async def test_click_requires_target(self, fake_engine):
        result = await BrowserClickTool().execute({"target": "  ", "_call_id": "c1"}, _ctx())
        assert not result.ok
        assert result.error_code == "invalid_arguments"

    @pytest.mark.anyio
    async def test_click_hits_worker(self, fake_engine):
        result = await BrowserClickTool().execute({"target": "#go", "_call_id": "c1"}, _ctx())
        assert result.ok
        assert ("click", "#go") in fake_engine.calls

    @pytest.mark.anyio
    async def test_type_requires_text_and_bounds_length(self, fake_engine):
        tool = BrowserTypeTool()
        bad = await tool.execute({"target": "#in", "text": 5, "_call_id": "c1"}, _ctx())
        assert bad.error_code == "invalid_arguments"
        long_text = "x" * (MAX_TYPE_CHARS + 1)
        result = await tool.execute({"target": "#in", "text": long_text, "_call_id": "c2"}, _ctx())
        assert result.error_code == "invalid_arguments"

    @pytest.mark.anyio
    async def test_extract_bounds_and_labels(self, fake_engine):
        result = await BrowserExtractTool().execute(
            {"selector": "main", "max_chars": 500, "_call_id": "c1"}, _ctx()
        )
        assert result.ok
        assert ("extract", "main", 500) in fake_engine.calls
        assert "untrusted" in result.content

    @pytest.mark.anyio
    async def test_extract_max_chars_validation(self, fake_engine):
        tool = BrowserExtractTool()
        result = await tool.execute({"max_chars": 0, "_call_id": "c1"}, _ctx())
        assert result.error_code == "invalid_arguments"
        result = await tool.execute(
            {"max_chars": MAX_EXTRACT_CHARS + 1, "_call_id": "c2"}, _ctx()
        )
        assert result.error_code == "invalid_arguments"


class TestLifecycle:
    @pytest.mark.anyio
    async def test_close_releases_worker(self, fake_engine):
        context = _ctx()
        await BrowserOpenTool().execute({"url": "https://example.com/", "_call_id": "c1"}, context)
        assert context.extra.get("browser_worker") is not None
        result = await BrowserCloseTool().execute({"_call_id": "c2"}, context)
        assert result.ok
        assert "closed" in result.content
        assert "browser_worker" not in context.extra
        assert fake_engine.closed

    @pytest.mark.anyio
    async def test_unavailable_error_type_exists(self):
        assert issubclass(BrowserUnavailableError, RuntimeError)

    def test_default_tools(self):
        tools = default_browser_tools()
        assert [t.spec().name for t in tools] == list(BROWSER_TOOL_NAMES)
        assert all(t.spec().risk == "high" for t in tools)
        assert all(not t.spec().parallel_safe for t in tools)


class _FakeRequest:
    def __init__(self, url: str, resource_type: str = "document"):
        self.url = url
        self.resource_type = resource_type


class _FakeRoute:
    """Stands in for a Playwright Route; records abort/continue decisions.

    The Playwright engine is not installed offline, so the guard's decision
    logic is exercised here with a fake route (the real ``page.route`` wiring
    is verified only when an engine is present).
    """

    def __init__(self, url: str, resource_type: str = "document"):
        self.request = _FakeRequest(url, resource_type)
        self.aborted = False
        self.continued = False

    async def abort(self, **kwargs):
        self.aborted = True

    async def continue_(self, **kwargs):
        self.continued = True


class TestNavigationGuard:
    """#14: document navigations are re-validated against netpolicy, so a
    link click / form submit / redirect cannot reach a non-public address."""

    @pytest.mark.anyio
    async def test_blocked_navigation_is_aborted(self):
        worker = browser_mod.PlaywrightWorker()
        route = _FakeRoute("http://127.0.0.1:8080/latest/meta-data")
        await worker._guard_route(route)
        assert route.aborted
        assert not route.continued

    @pytest.mark.anyio
    async def test_allowed_navigation_is_continued(self):
        worker = browser_mod.PlaywrightWorker()
        route = _FakeRoute("https://example.com/page")
        await worker._guard_route(route)
        assert route.continued
        assert not route.aborted

    @pytest.mark.anyio
    async def test_subresource_is_not_revalidated(self):
        # Sub-resources pass through even on a non-public host; re-resolving
        # every asset URL would be slow and is not the navigational vector.
        worker = browser_mod.PlaywrightWorker()
        route = _FakeRoute("http://127.0.0.1/asset.js", resource_type="script")
        await worker._guard_route(route)
        assert route.continued
        assert not route.aborted