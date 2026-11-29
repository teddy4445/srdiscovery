"""Numerical differential operators applied per trajectory."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data.transforms import finite_difference


@dataclass(frozen=True)
class DifferentialOperator:
    """Time derivative estimator. Applied independently to each trajectory, so
    it never mixes information across split partitions."""

    method: str = "central2"
    operator_id: str = "time_derivative/central2/v1"

    def apply(self, t: np.ndarray, x: np.ndarray) -> np.ndarray:
        return finite_difference(t, x, method=self.method)

    def to_dict(self) -> dict:
        return {"operator_id": self.operator_id, "method": self.method}
