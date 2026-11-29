"""Live progress events, read by the dashboard (``srdiscovery board``).

Like TensorBoard's event files: while a fit or a study trial runs, components append
one JSON object per line to ``events.jsonl`` in the output directory. Nothing is
written unless a sink is active, so library calls stay side-effect free.

>>> from srdiscovery.progress import log_to
>>> with log_to("runs/my_fit/events.jsonl"):
...     srdiscovery.fit(X, y)                       # search generations are logged

Event kinds: ``stage`` (``{"stage": "search"}``), ``search`` (one row per generation or
optimisation step: ``engine``, ``target``, ``step``, ``best``, ``median``, …) and
``status`` (``{"status": "completed"}``). Every event carries ``t`` (UNIX time) and
``kind``; the sink may add fixed fields such as ``trial_id``.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import math
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

__all__ = ["active", "emit", "log_to", "read_events"]

_SINK: contextvars.ContextVar[tuple[Path, dict] | None] = contextvars.ContextVar(
    "srdiscovery_progress_sink", default=None)


@contextlib.contextmanager
def log_to(path: str | os.PathLike, **fields: Any) -> Iterator[Path]:
    """Append progress events to ``path`` (JSON lines) inside the ``with`` block.
    ``fields`` are added to every event (e.g. ``trial_id``)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    token = _SINK.set((p, dict(fields)))
    try:
        yield p
    finally:
        _SINK.reset(token)


def active() -> bool:
    return _SINK.get() is not None


def _clean(v: Any) -> Any:
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if hasattr(v, "item"):          # numpy scalars
        return _clean(v.item())
    return v


def emit(kind: str, **payload: Any) -> None:
    """Append one event if a sink is active (never raises: progress is best-effort)."""
    sink = _SINK.get()
    if sink is None:
        return
    path, fields = sink
    rec = {"t": round(time.time(), 3), "kind": kind, **fields, **_clean(payload)}
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
    except OSError:  # pragma: no cover - a full disk must not kill a search
        pass


def read_events(path: str | os.PathLike, *, since: int = 0) -> tuple[list[dict], int]:
    """Events from line ``since`` on, and the next offset (tolerates a torn last line)."""
    p = Path(path)
    if not p.is_file():
        return [], since
    out, n = [], 0
    with open(p, encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            if n <= since:
                continue
            if not line.endswith("\n"):
                n -= 1
                break
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out, max(n, since)
