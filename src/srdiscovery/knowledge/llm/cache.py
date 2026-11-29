"""Replay cache for LLM scores.

The key covers everything that can change a reply: the expression with its
operator semantics (literal key using registry IDs, so ``pdiv`` and ``div``
never collide), the prompt ID and version, the model ID and revision, the
decoding parameters and the disclosure condition. Records keep the raw reply
and the parsed scores.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from ..._seeding import stable_hash
from ...expressions.ast import Call, Const, Expr

#: Constants are keyed at the precision shown to the model (``str(expr)`` uses 6
#: significant digits), so replies replay across numeric stacks whose last bits differ.
KEY_DIGITS = 6


def semantic_key(expr: Expr, digits: int = KEY_DIGITS) -> str:
    """Operator-ID structure with constants rounded to ``digits`` significant digits."""
    if isinstance(expr, Const):
        return format(float(expr.value), f".{digits}g")
    if isinstance(expr, Call):
        return f"{expr.op}(" + ",".join(semantic_key(a, digits) for a in expr.args) + ")"
    return expr.key()


def cache_key(*, expression_key: str, target: str, prompt_id: str, model_id: str,
              model_revision: str, decoding: dict, answer_disclosed: bool,
              context_fingerprint: str = "") -> str:
    return stable_hash({
        "expr": expression_key, "target": target, "prompt": prompt_id, "model": model_id,
        "revision": model_revision, "decoding": decoding, "disclosed": answer_disclosed,
        "context": context_fingerprint,
    }, 24)


HEADER_KEY = "_fixture_header"
#: Stack components whose last-bit behaviour can change which expressions search reaches.
STACK_KEYS = ("numpy", "scipy")


def stack_header() -> dict:
    import platform

    import numpy
    import scipy

    from ..._version import __version__

    return {"schema": 1, "numpy": numpy.__version__, "scipy": scipy.__version__,
            "python": platform.python_version(), "srdiscovery": __version__}


def stack_mismatch(header: dict) -> dict[str, tuple[str, str]]:
    """Components of ``STACK_KEYS`` whose recorded version differs from the running one."""
    if not header:
        return {}
    now = stack_header()
    return {k: (header.get(k), now[k]) for k in STACK_KEYS
            if header.get(k) is not None and header.get(k) != now[k]}


class ScoreCache:
    """JSONL-backed cache. ``read_only=True`` never writes (replay in CI)."""

    def __init__(self, path: str | Path | None = None, *, read_only: bool = False) -> None:
        self.path = Path(path) if path else None
        self.read_only = read_only
        self._data: dict[str, dict] = {}
        self._lock = threading.Lock()
        self.header: dict = {}
        if self.path and self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if HEADER_KEY in rec:
                        self.header = rec[HEADER_KEY]
                        continue
                    self._data[rec["key"]] = rec

    def __len__(self) -> int:
        return len(self._data)

    def get(self, key: str) -> dict | None:
        return self._data.get(key)

    def put(self, record: dict) -> None:
        if self.read_only:
            raise RuntimeError("cache is read-only (offline replay)")
        with self._lock:
            self._data[record["key"]] = record
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, sort_keys=True) + "\n")

    def records(self) -> list[dict]:
        return [self._data[k] for k in sorted(self._data)]
