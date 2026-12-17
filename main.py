#!/usr/bin/env python3
"""local-agent entry point.

Step 0 smoke entry: load and validate configuration, then report.  The
Textual UI, model client, and agent wiring land in step 1 (see README.md).
"""
from __future__ import annotations

import sys
from pathlib import Path

from config_loader.loader import load_config, validate_config
from errors import ConfigError


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    config_path = Path(args[0]) if args else None
    try:
        config = load_config(config_path)
    except ConfigError as exc:
        print(f"config error: {exc.message}", file=sys.stderr)
        return 2

    issues = validate_config(config)
    for issue in issues:
        print(f"[{issue.severity}] {issue.field}: {issue.message}")
    errors = [i for i in issues if i.severity == "error"]
    if errors:
        print(f"{len(errors)} configuration error(s); fix them before starting.", file=sys.stderr)
        return 1

    groups = ", ".join(
        name
        for name, on in (
            ("filesystem", config.tools.filesystem),
            ("terminal", config.tools.terminal),
            ("browser", config.tools.browser),
            ("http", config.tools.http),
            ("memory", config.tools.memory),
        )
        if on
    )
    sandbox = f"{'on' if config.sandbox.enabled else 'off'} ({config.sandbox.default_profile})"
    print(
        f"config OK  endpoint={config.model.base_url}  model={config.model.model}"
        f"  mode={config.app.default_mode}"
    )
    print(f"workspace={config.workspace.default_root}  sandbox={sandbox}  tools: {groups}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())