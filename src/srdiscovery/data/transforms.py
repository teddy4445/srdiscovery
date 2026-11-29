"""Fitted transforms: fit on a declared partition, transform declared signals."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from .schema import ObservationSet
from .split import SplitPlan


@runtime_checkable
class FittedTransform(Protocol):
    transform_id: str

    def fit(self, obs: ObservationSet, split: SplitPlan, *, partitions: Sequence[str]) -> FittedTransform: ...

    def transform(self, obs: ObservationSet) -> ObservationSet: ...

    def to_dict(self) -> dict: ...


@dataclass
class StandardScaler:
    """Per-column standardisation whose statistics come only from ``partitions``."""

    columns: Sequence[str]
    transform_id: str = "standard_scaler/v1"
    mean_: dict[str, float] = field(default_factory=dict)
    scale_: dict[str, float] = field(default_factory=dict)
    fitted_on: dict = field(default_factory=dict)

    def fit(self, obs: ObservationSet, split: SplitPlan, *, partitions: Sequence[str] = ("train",)):
        if "test" in partitions:
            raise ValueError("refusing to fit preprocessing on the outer test partition")
        mask = split.mask(obs, *partitions)
        for c in self.columns:
            v = obs.columns[c][mask]
            self.mean_[c] = float(v.mean())
            sd = float(v.std())
            self.scale_[c] = sd if sd > 0 else 1.0
        self.fitted_on = {"partitions": list(partitions), "n_rows": int(mask.sum())}
        return self

    def transform(self, obs: ObservationSet) -> ObservationSet:
        if not self.mean_:
            raise RuntimeError("transform used before fit")
        out = obs
        for c in self.columns:
            spec = obs.var(c)
            out = out.with_column(spec, (obs.columns[c] - self.mean_[c]) / self.scale_[c],
                                  origin="derived", transform=self.transform_id, source=[c])
        return out

    def to_dict(self) -> dict:
        return {"transform_id": self.transform_id, "mean": self.mean_, "scale": self.scale_,
                "fitted_on": self.fitted_on}


def finite_difference(t: np.ndarray, x: np.ndarray, *, method: str = "central2") -> np.ndarray:
    """Per-trajectory time derivative (no cross-trajectory fitting).

    ``central2``: second-order central differences with second-order one-sided
    edges (``numpy.gradient(edge_order=2)``).
    """
    if method != "central2":
        raise ValueError(f"unknown derivative method {method!r}")
    if len(t) < 3:
        raise ValueError("need at least three samples per trajectory for derivatives")
    return np.gradient(np.asarray(x, dtype=float), np.asarray(t, dtype=float), edge_order=2)
