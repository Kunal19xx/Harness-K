"""Application lifecycle (spec §6.1).

The :class:`Application` object owns lightweight services (config,
database, session store) and the Textual UI instance.  Construction never
launches browser/shell workers and never contacts the model server;
optional service problems are surfaced as warnings, not exceptions.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from config_loader.loader import AppConfig, ConfigIssue, load_config, validate_config
from errors import ConfigError
from model.client import close_model_client, configure_model_client
from permissions.policy import configure_audit_log
from sandbox.bubblewrap import SandboxCheck, validate_sandbox_environment
from storage.database import Database, initialize_database
from storage.sessions import SessionStore
from memory.manager import MemoryStore

if TYPE_CHECKING:
    from ui.chat import ChatApp


@dataclass
class Services:
    config: AppConfig
    db: Database
    store: SessionStore
    # User-managed memory notes (spec §6.14, step 7).  Cheap to construct:
    # SQLite DDL only; no model, browser, or shell workers.
    memory: MemoryStore | None = None
    # Sandbox capability check, probed once at startup.  ``None`` until the
    # probe completes; the terminal tool fails closed if it is not ok.
    sandbox_check: SandboxCheck | None = None


@dataclass
class Application:
    """Host application: services plus the Textual UI instance."""

    services: Services
    config_path: Path | None = None
    warnings: list[ConfigIssue] = field(default_factory=list)
    textual_app: "ChatApp | None" = None
    _started: bool = field(default=False, repr=False)


async def create_application(config_path: Path | None = None) -> Application:
    """Load configuration, initialize lightweight services, and construct
    the application.

    Raises :class:`errors.ConfigError` only for invalid mandatory settings;
    optional service failures are reported through application warnings.
    """
    config = load_config(config_path)
    issues = validate_config(config)
    errors = [i for i in issues if i.severity == "error"]
    if errors:
        detail = "; ".join(f"{i.field}: {i.message}" for i in errors)
        raise ConfigError(f"invalid configuration: {detail}")

    db_path = config.app.data_dir / "local-agent.db"
    # Storage is mandatory: corruption is a recoverable startup error and
    # the database is never silently overwritten (spec §6.13).
    db = initialize_database(db_path)
    store = SessionStore(db)
    configure_model_client(config.model.base_url, config.model.request_timeout)
    # Audit events land in the data directory (spec §6.12); redaction is
    # handled by the policy layer before anything is written.
    configure_audit_log(config.app.data_dir / "audit.log")
    # Probe sandbox capability once so the terminal tool can fail closed and
    # the UI can report it.  The probe is a fast, bounded subprocess; run it
    # off the event loop.
    sandbox_check = await asyncio.to_thread(validate_sandbox_environment)
    return Application(
        services=Services(
            config=config, db=db, store=store, memory=MemoryStore(db), sandbox_check=sandbox_check
        ),
        config_path=config_path,
        warnings=[i for i in issues if i.severity == "warning"],
    )


async def start_application(app: Application) -> None:
    """Start the Textual interface and required lightweight background
    tasks.  Idempotent; health checks run as background tasks so the UI is
    never blocked.  Clean shutdown is handled by :func:`shutdown_application`.
    """
    if app._started:
        return
    app._started = True
    from ui.chat import ChatApp  # lazy import keeps construction lightweight

    ui = ChatApp(app)
    app.textual_app = ui
    await ui.run_async()


async def shutdown_application(app: Application) -> None:
    """Stop active runs, cancel outstanding tasks, close HTTP clients, and
    checkpoint persistent state.  Bounded timeouts; never leaves child
    processes running.
    """
    if not app._started:
        return
    app._started = False
    ui = app.textual_app
    if ui is not None:
        try:
            await asyncio.wait_for(ui.cleanup(), timeout=5.0)
        except Exception:
            pass
    # Close any managed sandbox shell sessions and drop the approval handler.
    try:
        from tools.terminal import close_all_sessions

        await asyncio.wait_for(close_all_sessions(), timeout=2.0)
    except Exception:
        pass
    try:
        from permissions.approval import set_approval_handler

        set_approval_handler(None)
    except Exception:
        pass
    await close_model_client()
    app.services.db.close()