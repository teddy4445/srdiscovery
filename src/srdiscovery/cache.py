"""Content-keyed in-process memo for expensive fitted components.

Arms of one study often share an identical teacher, reconstructor or generator
library (same training rows, options and seed). ``fitted`` returns the cached object
when the content key matches, so the fit runs once per data condition. Keys hash the
component kind, its options, the exact training arrays and the seed; anything else
would risk reusing a model fitted on different rows. Hits and misses are counted so
reports can show the saving. The cache never crosses processes and never touches disk.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import numpy as np

from ._seeding import stable_hash

_CACHE: OrderedDict[str, Any] = OrderedDict()
MAX_ENTRIES = 32
STATS = {"hits": 0, "misses": 0}


def array_digest(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes() if a.dtype != object else repr(a.tolist()).encode())
    return h.hexdigest()[:24]


def content_key(kind: str, options: Any, *arrays, seed: Any = None) -> str:
    return stable_hash([kind, options, array_digest(*arrays), seed], 24)


def fitted(key: str, build: Callable[[], Any]) -> Any:
    if key in _CACHE:
        STATS["hits"] += 1
        _CACHE.move_to_end(key)
        return _CACHE[key]
    STATS["misses"] += 1
    obj = build()
    _CACHE[key] = obj
    while len(_CACHE) > MAX_ENTRIES:
        _CACHE.popitem(last=False)
    return obj


def clear() -> None:
    _CACHE.clear()
    STATS.update(hits=0, misses=0)
