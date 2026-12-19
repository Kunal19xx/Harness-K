#!/usr/bin/env python3
"""local-agent entry point (step 1: chat UI over Basalt).

Usage:
    python main.py [path/to/settings.toml] [--workspace DIR] [--version]

Environment overrides: LOCAL_AGENT_BASE_URL (legacy BCHAT_URL),
LOCAL_AGENT_WORKSPACE (workspace root), LOCAL_AGENT_DATA_DIR.

L-07: ``--workspace`` is the flag form of LOCAL_AGENT_WORKSPACE (the flag
wins); ``--help`` and ``--version`` come from argparse.  The ``harness-k``
launcher (``scripts/install.sh``) passes remaining arguments through to
this entry point.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import tomllib
from pathlib import Path

from app.application import create_application, shutdown_application, start_application
from errors import ConfigError, HarnessError


def _version_string() -> str:
    """Package version when installed; otherwise read pyproject.toml."""
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("local-agent")
        except PackageNotFoundError:
            pass
    except Exception:  # pragma: no cover - defensive
        pass
    try:
        pyproject = Path(__file__).resolve().parent / "pyproject.toml"
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        return str(data["project"]["version"])
    except Exception:  # pragma: no cover - defensive
        return "0.1.0"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harness-k",
        description=(
            "local-agent TUI: chat and agent mode over an "
            "OpenAI-compatible server."
        ),
    )
    parser.add_argument(
        "config",
        nargs="?",
        metavar="SETTINGS",
        help=(
            "path to settings.toml (default: config/settings.toml in the "
            "project tree)"
        ),
    )
    parser.add_argument(
        "--workspace",
        metavar="DIR",
        help=(
            "workspace root for the file tools (same as "
            "LOCAL_AGENT_WORKSPACE; the flag wins)"
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"harness-k {_version_string()}"
    )
    return parser


async def amain(config_path: Path | None) -> int:
    try:
        app = await create_application(config_path)
    except ConfigError as exc:
        print(f"config error: {exc.message}", file=sys.stderr)
        return 2
    except HarnessError as exc:
        print(f"startup error: {exc.message}", file=sys.stderr)
        return 2
    try:
        await start_application(app)
    finally:
        await shutdown_application(app)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(
        list(sys.argv[1:] if argv is None else argv)
    )
    if args.workspace:
        # The config loader reads LOCAL_AGENT_WORKSPACE at load time.
        os.environ["LOCAL_AGENT_WORKSPACE"] = str(
            Path(args.workspace).expanduser()
        )
    return asyncio.run(
        amain(Path(args.config) if args.config else None)
    )


if __name__ == "__main__":
    raise SystemExit(main())