#!/usr/bin/env python3
"""local-agent entry point (step 1: chat UI over Basalt).

Usage:
    python main.py [path/to/settings.toml]

Environment overrides: LOCAL_AGENT_BASE_URL (legacy BCHAT_URL),
LOCAL_AGENT_WORKSPACE (workspace root), LOCAL_AGENT_DATA_DIR.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from app.application import create_application, shutdown_application, start_application
from errors import ConfigError, HarnessError


async def amain(argv: list[str]) -> int:
    config_path = Path(argv[0]) if argv else None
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
    args = list(sys.argv[1:] if argv is None else argv)
    return asyncio.run(amain(args))


if __name__ == "__main__":
    raise SystemExit(main())