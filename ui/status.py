"""Status line composition (spec §11).

Keeps the bchat status layout: connection dot, model, context estimate,
tokens/second, temperature, system-prompt and auto-fold indicators.
Context estimates are labelled approximate with a leading ``~``.
"""
from __future__ import annotations

from typing import Sequence

from rich.text import Text


def format_status(
    *,
    online: bool | None,
    model: str,
    ctx_used: int,
    ctx_total: int,
    ctx_approx: bool = False,
    last_tps: float = 0.0,
    temp: float | None = None,
    has_system: bool = False,
    autocollapse: bool = True,
    mode: str | None = None,
    yolo: bool = False,
    agent_counters: tuple[int, int] | None = None,
    skills: Sequence[str] | None = None,
    notes: int | None = None,
) -> Text:
    dot = "●" if online else ("○" if online is False else "…")
    state = "online" if online else ("OFFLINE" if online is False else "connecting")
    parts = [f"{dot} {state}", model, f"ctx {'~' if ctx_approx else ''}{ctx_used}/{ctx_total}"]
    if last_tps:
        parts.append(f"{last_tps:.0f} t/s")
    if temp is not None:
        parts.append(f"temp {temp}")
    if has_system:
        parts.append("system prompt on")
    parts.append("auto-fold on" if autocollapse else "auto-fold off")
    if mode:
        parts.append(f"mode: {mode}")
    if yolo:
        parts.append("⚠ yolo ON")
    if skills:
        parts.append(f"skills: {', '.join(skills)}")
    if notes is not None:
        parts.append(f"notes: {notes}")
    if agent_counters is not None:
        step, tool_calls = agent_counters
        parts.append(f"step {step} · tools {tool_calls}")
    return Text("  ·  ".join(parts))