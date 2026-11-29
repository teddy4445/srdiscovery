"""Paired comparisons and grouped bootstrap.

All tests take *paired* values (same split / seed / source unit in both
arms). Pairing is the caller's responsibility; ``pair_records`` builds
pairs from persisted metric records by matching every condition column
except the compared axis.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class PairedTestResult:
    test: str
    n_pairs: int
    statistic: float | None
    p_value: float | None
    mean_difference: float | None
    median_difference: float | None
    ci_low: float | None = None
    ci_high: float | None = None
    unavailable_reason: str | None = None
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _clean_pairs(a: Sequence[float], b: Sequence[float]) -> tuple[np.ndarray, np.ndarray, int]:
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    if xa.shape != xb.shape:
        raise ValueError("paired samples must have the same length")
    ok = np.isfinite(xa) & np.isfinite(xb)
    return xa[ok], xb[ok], int((~ok).sum())


def paired_t_test(a: Sequence[float], b: Sequence[float]) -> PairedTestResult:
    """Paired t-test on ``a - b`` (two-sided). Nonfinite pairs are dropped and counted."""
    from scipy import stats

    x, y, dropped = _clean_pairs(a, b)
    d = x - y
    if len(d) < 2:
        return PairedTestResult("paired_t", len(d), None, None, None, None,
                                unavailable_reason="fewer than two valid pairs",
                                details={"dropped_nonfinite": dropped})
    if np.allclose(d, d[0]):
        return PairedTestResult("paired_t", len(d), None, None, float(d.mean()), float(np.median(d)),
                                unavailable_reason="zero variance of differences",
                                details={"dropped_nonfinite": dropped})
    res = stats.ttest_rel(x, y)
    se = float(np.std(d, ddof=1) / np.sqrt(len(d)))
    tcrit = float(stats.t.ppf(0.975, len(d) - 1))
    return PairedTestResult("paired_t", len(d), float(res.statistic), float(res.pvalue),
                            float(d.mean()), float(np.median(d)), float(d.mean() - tcrit * se),
                            float(d.mean() + tcrit * se), details={"dropped_nonfinite": dropped})


def wilcoxon_signed_rank(a: Sequence[float], b: Sequence[float]) -> PairedTestResult:
    """Wilcoxon signed-rank test on paired differences (two-sided, zero diffs dropped)."""
    from scipy import stats

    x, y, dropped = _clean_pairs(a, b)
    d = x - y
    nz = d[d != 0]
    if len(nz) < 1:
        return PairedTestResult("wilcoxon", len(d), None, None,
                                float(d.mean()) if len(d) else None,
                                float(np.median(d)) if len(d) else None,
                                unavailable_reason="no non-zero paired differences",
                                details={"dropped_nonfinite": dropped})
    res = stats.wilcoxon(x, y, zero_method="wilcox")
    return PairedTestResult("wilcoxon", len(d), float(res.statistic), float(res.pvalue),
                            float(d.mean()), float(np.median(d)),
                            details={"dropped_nonfinite": dropped, "n_nonzero": int(len(nz))})


def grouped_bootstrap_ci(values: Sequence[float], groups: Sequence[str] | None = None, *,
                         statistic: Callable[[np.ndarray], float] = np.mean,
                         n_resamples: int = 2000, confidence: float = 0.95,
                         seed: int = 0) -> dict:
    """Percentile bootstrap CI resampling whole groups (e.g. trajectories).

    With ``groups=None`` each value is its own group. Deterministic for a seed.
    """
    v = np.asarray(values, dtype=float)
    g = np.asarray(groups if groups is not None else np.arange(len(v))).astype(str)
    ok = np.isfinite(v)
    v, g = v[ok], g[ok]
    if len(v) == 0:
        return {"estimate": None, "low": None, "high": None, "n_groups": 0,
                "unavailable_reason": "no finite values"}
    labels = sorted(set(g.tolist()))
    idx = {lab: np.flatnonzero(g == lab) for lab in labels}
    rng = np.random.default_rng(seed)
    stats_ = np.empty(n_resamples)
    for i in range(n_resamples):
        pick = rng.integers(len(labels), size=len(labels))
        rows = np.concatenate([idx[labels[j]] for j in pick])
        stats_[i] = statistic(v[rows])
    alpha = (1 - confidence) / 2
    return {"estimate": float(statistic(v)), "low": float(np.quantile(stats_, alpha)),
            "high": float(np.quantile(stats_, 1 - alpha)), "n_groups": len(labels),
            "n_resamples": n_resamples, "confidence": confidence, "seed": seed}


def pair_records(records: Iterable[Mapping], *, axis: str, a: str, b: str, metric: str,
                 scope: str | None = None, split: str = "test", target: str | None = None,
                 pair_keys: Sequence[str] | None = None) -> tuple[list[float], list[float], list[dict]]:
    """Pair persisted metric rows that differ only in ``axis`` (``a`` vs ``b``).

    ``records`` are rows from ``metrics.parquet`` (condition columns
    ``cond_<axis>`` plus ``seed``). Rows with a missing value in either arm are
    kept as NaN so the caller can count them.
    """
    col = axis if axis.startswith("cond_") else f"cond_{axis}"
    rows = [r for r in records if r.get("metric") == metric and r.get("split") == split
            and (scope is None or r.get("scope") == scope)
            and (target is None or r.get("target") == target)]
    if pair_keys is None:
        pair_keys = sorted({k for r in rows for k in r if k.startswith("cond_") and k != col}
                           | {"seed", "target"})
    groups: dict[tuple, dict[str, float | None]] = {}
    for r in rows:
        arm = r.get(col)
        if arm not in (a, b):
            continue
        key = tuple(str(r.get(k)) for k in pair_keys)
        groups.setdefault(key, {})[arm] = r.get("value")
    xa, xb, keys = [], [], []
    for key, arms in sorted(groups.items()):
        if a in arms and b in arms:
            va, vb = arms[a], arms[b]
            xa.append(np.nan if va is None else float(va))
            xb.append(np.nan if vb is None else float(vb))
            keys.append(dict(zip(pair_keys, key)))
    return xa, xb, keys


def compare_arms(records: Iterable[Mapping], *, axis: str, a: str, b: str, metric: str,
                 scope: str | None = None, split: str = "test", test: str = "paired_t",
                 target: str | None = None) -> dict:
    xa, xb, keys = pair_records(list(records), axis=axis, a=a, b=b, metric=metric, scope=scope,
                                split=split, target=target)
    fn = {"paired_t": paired_t_test, "wilcoxon": wilcoxon_signed_rank}[test]
    res = fn(xa, xb) if xa else PairedTestResult(test, 0, None, None, None, None,
                                                 unavailable_reason="no matched pairs")
    return {"axis": axis, "a": a, "b": b, "metric": metric, "scope": scope, "split": split,
            "difference": f"{a} - {b}", **res.to_dict(), "pairs": keys}
