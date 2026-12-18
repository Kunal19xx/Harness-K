"""Step 6 unit tests: shared network destination policy (spec §6.9/§6.10,
§17 rule 12).

Covers scheme allow-listing, credential/userinfo rejection, literal-IP
blocking (loopback, RFC1918, link-local/cloud metadata, CGNAT,
multicast, reserved), hostname resolution rules (all records must be
public, DNS failure fails closed), and that resolution runs off the
event loop.
"""
from __future__ import annotations

import asyncio
import socket

import pytest

from tools import netpolicy
from tools.netpolicy import BlockedDestinationError, check_destination, validate_url


class TestValidateUrl:
    @pytest.mark.parametrize("url", ["http://example.com", "https://example.com/x?y=1"])
    def test_http_allowed(self, url):
        assert validate_url(url) == url

    @pytest.mark.parametrize(
        "url",
        [
            "file:///etc/passwd",
            "data:text/html,hi",
            "javascript:alert(1)",
            "ftp://example.com",
            "chrome://settings",
            "view-source:https://example.com",
        ],
    )
    def test_other_schemes_rejected(self, url):
        with pytest.raises(BlockedDestinationError):
            validate_url(url)

    @pytest.mark.parametrize("url", ["", "   ", "http://", "https://", None, 42])
    def test_missing_or_invalid_input(self, url):
        with pytest.raises(BlockedDestinationError):
            validate_url(url)

    def test_userinfo_rejected(self):
        with pytest.raises(BlockedDestinationError, match="credentials"):
            validate_url("http://user:pass@example.com/")

    def test_bad_port_rejected(self):
        with pytest.raises(BlockedDestinationError):
            validate_url("http://example.com:0/")
        with pytest.raises(BlockedDestinationError):
            validate_url("http://example.com:99999/")

    def test_malformed_rejected(self):
        with pytest.raises(BlockedDestinationError):
            validate_url("http://[not-an-ip/")


class TestLiteralAddresses:
    @pytest.mark.parametrize(
        "host",
        [
            "127.0.0.1",
            "127.8.8.8",
            "10.0.0.5",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",  # cloud metadata
            "169.254.1.1",
            "100.64.0.1",  # CGNAT
            "0.0.0.0",
            "224.0.0.1",  # multicast
            "240.0.0.1",  # reserved
            "::1",
            "fe80::1",
            "fc00::1",
            "::ffff:127.0.0.1",
        ],
    )
    @pytest.mark.anyio
    async def test_non_public_blocked(self, host):
        bracketed = f"[{host}]" if ":" in host else host
        with pytest.raises(BlockedDestinationError):
            await check_destination(f"http://{bracketed}/")

    @pytest.mark.parametrize(
        "host",
        ["8.8.8.8", "93.184.216.34", "1.1.1.1", "2606:4700:4700::1111"],
    )
    @pytest.mark.anyio
    async def test_public_allowed(self, host):
        bracketed = f"[{host}]" if ":" in host else host
        url = await check_destination(f"https://{bracketed}/path")
        assert url.startswith("https://")


class TestHostnameResolution:
    @staticmethod
    def _fake_getaddrinfo(records):
        def fake(host, port, *args, **kwargs):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (r, port)) for r in records]

        return fake

    @pytest.mark.anyio
    async def test_hostname_resolving_to_loopback_blocked(self, monkeypatch):
        monkeypatch.setattr(
            socket, "getaddrinfo", self._fake_getaddrinfo(["127.0.0.1"])
        )
        with pytest.raises(BlockedDestinationError):
            await check_destination("http://localhost/")

    @pytest.mark.anyio
    async def test_mixed_records_rejected(self, monkeypatch):
        # One public + one private record: the hostname must be rejected
        # outright (no mixed-target bypass).
        monkeypatch.setattr(
            socket, "getaddrinfo", self._fake_getaddrinfo(["93.184.216.34", "10.0.0.7"])
        )
        with pytest.raises(BlockedDestinationError):
            await check_destination("http://mixed.example/")

    @pytest.mark.anyio
    async def test_dns_failure_fails_closed(self, monkeypatch):
        def fake(host, port, *args, **kwargs):
            raise socket.gaierror("nodename nor servname provided")

        monkeypatch.setattr(socket, "getaddrinfo", fake)
        with pytest.raises(BlockedDestinationError, match="cannot resolve"):
            await check_destination("http://nope.invalid/")

    @pytest.mark.anyio
    async def test_public_hostname_allowed(self, monkeypatch):
        monkeypatch.setattr(
            socket, "getaddrinfo", self._fake_getaddrinfo(["93.184.216.34"])
        )
        addrs = await netpolicy.resolve_public("example.com")
        assert addrs == ["93.184.216.34"]

    @pytest.mark.anyio
    async def test_resolution_runs_off_event_loop(self, monkeypatch):
        # getaddrinfo executes in a worker thread: prove the event loop
        # is not blocked while a slow resolution is in flight.
        import threading

        started = threading.Event()
        release = threading.Event()

        def slow(host, port, *args, **kwargs):
            started.set()
            release.wait(timeout=2)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

        monkeypatch.setattr(socket, "getaddrinfo", slow)

        async def tick():
            for _ in range(50):
                await asyncio.sleep(0.01)

        task = asyncio.create_task(check_destination("http://slow.example/"))
        assert await asyncio.to_thread(started.wait, 2)
        await tick()  # loop kept running while the thread blocked
        release.set()
        await task