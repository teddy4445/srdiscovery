"""Pareto archive and selection policies (deterministic tie-breaking)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .protocol import Candidate


def _err(c: Candidate, which: str = "train") -> float:
    sb = c.train if which == "train" else c.validation
    if sb is None or not sb.valid:
        return float("inf")
    return float(sb.terms.get("nmse", sb.total))


class ParetoArchive:
    """Non-dominated set over (error, complexity), both minimised.

    Ties are broken deterministically by the literal expression key, so the
    archive content does not depend on insertion order among equal points.
    """

    def __init__(self, error_term: str | None = "nmse") -> None:
        self.error_term = error_term
        self._items: dict[str, Candidate] = {}

    def _point(self, c: Candidate) -> tuple[float, float]:
        if not c.train.valid:
            return (float("inf"), c.complexity)
        if self.error_term is None:
            return (float(c.train.total), c.complexity)
        return (float(c.train.terms.get(self.error_term, c.train.total)), c.complexity)

    def add(self, cand: Candidate) -> bool:
        if not cand.train.valid:
            return False
        e, cx = self._point(cand)
        key = cand.key
        if key in self._items:
            return False
        for other in list(self._items.values()):
            oe, ocx = self._point(other)
            if (oe <= e and ocx <= cx) and (oe < e or ocx < cx or other.key < key):
                return False
        for k, other in list(self._items.items()):
            oe, ocx = self._point(other)
            if (e <= oe and cx <= ocx) and (e < oe or cx < ocx or key < other.key):
                del self._items[k]
        self._items[key] = cand
        return True

    def update(self, cands: Iterable[Candidate]) -> None:
        for c in cands:
            self.add(c)

    def members(self) -> list[Candidate]:
        return sorted(self._items.values(), key=lambda c: (c.complexity, self._point(c)[0], c.key))

    def __len__(self) -> int:
        return len(self._items)


POLICIES = ("pareto_error_complexity", "best_validation", "best_train")


@dataclass(frozen=True)
class SelectionPolicy:
    """Selects one candidate using only train/validation scores.

    ``pareto_error_complexity``: among candidates whose validation NMSE is
    within ``rel_tol`` (relative) or ``abs_tol`` of the best, pick the least
    complex; ties broken by error then literal key.
    """

    policy: str = "pareto_error_complexity"
    partition: str = "validation"
    rel_tol: float = 0.1
    abs_tol: float = 1e-6

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"unknown selection policy {self.policy!r}")
        if self.partition not in ("train", "validation"):
            raise ValueError("selection may only use the train or validation partition")

    def select(self, candidates: list[Candidate]) -> int:
        which = "train" if self.policy == "best_train" else self.partition
        errs = np.array([_err(c, which) for c in candidates])
        if not len(candidates) or not np.isfinite(errs).any():
            raise ValueError("no valid candidate to select")
        order = sorted(range(len(candidates)),
                       key=lambda i: (errs[i], candidates[i].complexity, candidates[i].key))
        if self.policy in ("best_validation", "best_train"):
            return order[0]
        best = errs[order[0]]
        thresh = best + max(self.rel_tol * abs(best), self.abs_tol)
        ok = [i for i in range(len(candidates)) if errs[i] <= thresh]
        return min(ok, key=lambda i: (candidates[i].complexity, errs[i], candidates[i].key))

    def to_dict(self) -> dict:
        return {"policy": self.policy, "partition": self.partition, "rel_tol": self.rel_tol,
                "abs_tol": self.abs_tol}

    @classmethod
    def from_dict(cls, d: dict | None) -> SelectionPolicy:
        return cls(**(d or {}))
