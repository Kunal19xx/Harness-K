"""Network destination policy shared by the HTTP and browser tools
(spec §6.9/§6.10, §17 rule 12).

Only URLs and resolved addresses are inspected here — no response data
is ever buffered by this module, keeping the network tools RAM-lean by
construction.

Policy:

- ``http``/``https`` schemes only; ``file:``, ``data:``, ``javascript:``
  and browser-internal schemes are rejected.
- No embedded credentials (userinfo) in URLs.
- Every resolved address must be a **public unicast** address:
  loopback, private (RFC1918/ULA), link-local (including the cloud
  metadata range 169.254.0.0/16), CGNAT, multicast, and reserved ranges
  are blocked.  Hostnames with any blocked record are rejected outright
  (no mixed A/AAAA bypass).

Residual risk (documented): DNS results are validated before connecting,
but the resolver could answer differently at connect time (rebinding).
Per-hop revalidation on every redirect keeps the window small; full
pinning would require a custom transport layer and is a possible future
hardening.
"""
from __future__ import annotations

import asyncio
import ipaddress
import socket
from urllib.parse import urlsplit

ALLOWED_SCHEMES = frozenset({"http", "https"})


class BlockedDestinationError(ValueError):
    """The destination is not allowed by policy."""


def _check_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
    # Deliberately explicit rather than relying on ``is_global`` alone:
    # Python 3.14 reports multicast ranges as global, and the property
    # semantics have shifted across releases.  An address is allowed
    # only if it is not in any blocked category.
    blocked = (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )
    if blocked:
        raise BlockedDestinationError(
            f"destination {ip} is not a public address "
            "(loopback/private/link-local/metadata/multicast/reserved "
            "ranges are blocked)"
        )


def validate_url(url: object) -> str:
    """Structural validation of one URL; returns the trimmed URL.

    Raises :class:`BlockedDestinationError` for anything outside the
    policy (scheme, missing host, embedded credentials, bad port).
    """
    if not isinstance(url, str) or not url.strip():
        raise BlockedDestinationError("url is required")
    url = url.strip()
    try:
        parts = urlsplit(url)
        host = parts.hostname
        port = parts.port
    except ValueError as exc:
        raise BlockedDestinationError(f"malformed url: {exc}") from exc
    if parts.scheme.lower() not in ALLOWED_SCHEMES:
        raise BlockedDestinationError(
            f"scheme {parts.scheme!r} is not allowed (http/https only; "
            "file:, data:, and browser-internal schemes are rejected)"
        )
    if not host:
        raise BlockedDestinationError("url has no host")
    if parts.username or parts.password:
        raise BlockedDestinationError("url must not embed credentials (userinfo)")
    if port is not None and not 1 <= port <= 65535:
        raise BlockedDestinationError("invalid port")
    return url


async def resolve_public(host: str, port: int = 443) -> list[str]:
    """Resolve ``host`` and require **every** returned address to be public.

    ``getaddrinfo`` runs in a worker thread so the Textual event loop is
    never blocked.  Returns the validated address list (kept for future
    connection pinning).
    """
    host = host.rstrip(".").lower()
    try:
        infos = await asyncio.to_thread(
            socket.getaddrinfo, host, port, proto=socket.IPPROTO_TCP
        )
    except socket.gaierror as exc:
        raise BlockedDestinationError(f"cannot resolve {host!r}: {exc}") from exc
    addrs: list[str] = []
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0])
        except ValueError:
            continue
        _check_ip(ip)
        addrs.append(info[4][0])
    if not addrs:
        raise BlockedDestinationError(f"{host!r} did not resolve to any address")
    return addrs


async def check_destination(url: str) -> str:
    """Full destination policy check for one request (or redirect hop).

    Literal IPs are validated directly; hostnames are resolved and every
    record must be public.  Returns the validated URL.
    """
    url = validate_url(url)
    parts = urlsplit(url)
    host = parts.hostname or ""
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        ipaddress.ip_address(host)
    except ValueError:
        await resolve_public(host, port)
    else:
        _check_ip(ipaddress.ip_address(host))
    return url