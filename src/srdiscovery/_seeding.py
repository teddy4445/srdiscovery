"""Reproducible, independent seed streams derived by stable hashing."""

from __future__ import annotations

import hashlib
import json
from typing import Any

STREAMS = ("data", "split", "corruption", "training", "search", "validation")


def stable_hash(obj: Any, length: int = 16) -> str:
    """SHA-256 of a canonical JSON encoding (independent of PYTHONHASHSEED)."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def derive_seed(base: int, *keys: Any) -> int:
    """Derive a 32-bit seed for stream ``keys`` from ``base``.

    Streams are independent: changing the search stream never changes the
    data or split stream for the same base seed.
    """
    digest = hashlib.sha256(json.dumps([int(base), *map(str, keys)]).encode()).digest()
    return int.from_bytes(digest[:4], "little")


def seed_plan(base: int, condition_key: str = "") -> dict[str, int]:
    return {s: derive_seed(base, s, condition_key) for s in STREAMS}
