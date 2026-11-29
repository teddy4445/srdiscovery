"""Predictive metrics and the metric record schema."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

METRIC_DIRECTIONS = {
    "mae": "minimize", "mse": "minimize", "rmse": "minimize", "nmse": "minimize",
    "r2": "maximize", "complexity": "minimize", "rollout_rmse": "minimize",
    "rollout_nmse": "minimize", "rollout_failures": "minimize", "structure_recovered": "maximize",
    "literal_match": "maximize", "canonical_match": "maximize", "max_rel_error": "minimize",
    "runtime_seconds": "minimize", "search_evaluations": "minimize",
    "literal_ted": "minimize", "canonical_ted": "minimize", "teacher_fidelity_nmse": "minimize",
    "model_calls": "minimize", "model_failures": "minimize",
}


@dataclass(frozen=True)
class MetricRecord:
    """One evidence value with explicit scope.

    ``scope`` separates kinds of evidence: ``observed_label`` (error against
    measured labels), ``derivative_label`` (error against estimated
    derivatives), ``rollout`` (simulated trajectories vs. observed states),
    ``structure`` (agreement with a reference law) and ``cost``.
    """

    metric: str
    value: float | None
    scope: str
    split: str
    target: str = ""
    units: str = ""
    direction: str = ""
    reference_source: str = "observed"
    grouping_unit: str = "sample"
    n: int | None = None
    unavailable_reason: str | None = None

    def to_dict(self) -> dict:
        v = self.value
        finite = v is not None and bool(np.isfinite(v))
        reason = self.unavailable_reason or (None if finite else "value unavailable or nonfinite")
        return {
            "metric": self.metric,
            "value": float(v) if finite and v is not None else None,
            "scope": self.scope,
            "split": self.split,
            "target": self.target,
            "units": self.units,
            "direction": self.direction or METRIC_DIRECTIONS.get(self.metric, ""),
            "reference_source": self.reference_source,
            "grouping_unit": self.grouping_unit,
            "n": self.n,
            "unavailable_reason": reason,
        }


def mae(pred, y) -> float:
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(y))))


def mse(pred, y) -> float:
    return float(np.mean((np.asarray(pred) - np.asarray(y)) ** 2))


def rmse(pred, y) -> float:
    return float(np.sqrt(mse(pred, y)))


def r2(pred, y) -> float:
    y = np.asarray(y)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    ss_res = float(np.sum((np.asarray(pred) - y) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def nmse(pred, y) -> float:
    var = float(np.var(y))
    return mse(pred, y) / var if var > 0 else float("nan")


def prediction_metrics(pred: np.ndarray, y: np.ndarray, *, split: str, target: str,
                       scope: str = "observed_label", units: str = "",
                       reference_source: str = "observed",
                       grouping_unit: str = "sample") -> list[MetricRecord]:
    pred = np.asarray(pred, dtype=float)
    y = np.asarray(y, dtype=float)
    n = int(y.size)
    if n == 0:
        return [MetricRecord(m, None, scope, split, target, units, reference_source=reference_source,
                             grouping_unit=grouping_unit, n=0, unavailable_reason="empty split")
                for m in ("mae", "rmse", "nmse", "r2")]
    if not np.all(np.isfinite(pred)):
        bad = int((~np.isfinite(pred)).sum())
        return [MetricRecord(m, None, scope, split, target, units, reference_source=reference_source,
                             grouping_unit=grouping_unit, n=n,
                             unavailable_reason=f"nonfinite predictions on {bad} points")
                for m in ("mae", "rmse", "nmse", "r2")]
    out = []
    for name, fn, u in (("mae", mae, units), ("rmse", rmse, units), ("nmse", nmse, ""), ("r2", r2, "")):
        out.append(MetricRecord(name, fn(pred, y), scope, split, target, u,
                                reference_source=reference_source, grouping_unit=grouping_unit, n=n))
    return out
