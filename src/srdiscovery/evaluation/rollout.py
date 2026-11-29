"""Trajectory rollout evidence on held-out trajectories."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..data.schema import Trajectory
from ..dynamics.simulators import SimulationContext, Simulator
from ..expressions.models import EquationSystem
from .prediction import MetricRecord


def rollout_metrics(system: EquationSystem, trajectories: Sequence[Trajectory], *, split: str,
                    solver: dict | None = None) -> tuple[list[MetricRecord], list[dict]]:
    """Simulate from each trajectory's first observed state and compare.

    Returns aggregate metrics (replication unit: trajectory) and one record
    per trajectory including failures and their reasons.
    """
    solver = dict(solver or {})
    sim = Simulator()
    per_traj: list[dict] = []
    nmses, rmses = [], []
    failures = 0
    for tr in trajectories:
        obs = tr.matrix(system.states)
        ctx = SimulationContext(obs[0], tr.t, **solver)
        res = sim.rollout(system, ctx)
        rec: dict[str, Any] = {"trajectory_id": tr.group_id, "status": res.status,
                               "reason": res.reason, "nfev": res.nfev}
        if res.ok:
            err = res.y - obs
            var = np.var(obs, axis=0)
            var = np.where(var > 0, var, 1.0)
            traj_nmse = float(np.mean(np.mean(err ** 2, axis=0) / var))
            traj_rmse = float(np.sqrt(np.mean(err ** 2)))
            rec.update({"nmse": traj_nmse, "rmse": traj_rmse,
                        **{f"rmse_{s}": float(np.sqrt(np.mean(err[:, i] ** 2)))
                           for i, s in enumerate(system.states)}})
            nmses.append(traj_nmse)
            rmses.append(traj_rmse)
        else:
            failures += 1
        per_traj.append(rec)
    n = len(trajectories)
    reason = None if nmses else "all rollouts failed" if n else "no trajectories"
    metrics = [
        MetricRecord("rollout_nmse", float(np.mean(nmses)) if nmses else None, "rollout", split,
                     "state", grouping_unit="trajectory", n=len(nmses), unavailable_reason=reason),
        MetricRecord("rollout_rmse", float(np.mean(rmses)) if rmses else None, "rollout", split,
                     "state", grouping_unit="trajectory", n=len(rmses), unavailable_reason=reason),
        MetricRecord("rollout_failures", float(failures), "rollout", split, "state",
                     grouping_unit="trajectory", n=n),
    ]
    return metrics, per_traj


def _aggregate(per: list[dict], n: int, split: str, extra: dict | None = None) -> list[MetricRecord]:
    ok = [r for r in per if r["status"] == "ok"]
    reason = None if ok else "all rollouts failed" if n else "no trajectories"
    recs = [
        MetricRecord("rollout_nmse", float(np.mean([r["nmse"] for r in ok])) if ok else None,
                     "rollout", split, "state", grouping_unit="trajectory", n=len(ok),
                     unavailable_reason=reason),
        MetricRecord("rollout_rmse", float(np.mean([r["rmse"] for r in ok])) if ok else None,
                     "rollout", split, "state", grouping_unit="trajectory", n=len(ok),
                     unavailable_reason=reason),
        MetricRecord("rollout_failures", float(n - len(ok)), "rollout", split, "state",
                     grouping_unit="trajectory", n=n),
    ]
    for k, v in (extra or {}).items():
        recs.append(MetricRecord(k, v, "rollout", split, "state", grouping_unit="trajectory", n=n))
    return recs


def _score(tr, y, states) -> dict:
    obs = tr.matrix(states)
    err = y - obs
    var = np.where(np.var(obs, axis=0) > 0, np.var(obs, axis=0), 1.0)
    return {"nmse": float(np.mean(np.mean(err ** 2, axis=0) / var)),
            "rmse": float(np.sqrt(np.mean(err ** 2)))}


def discrete_rollout_metrics(system: EquationSystem, trajectories: Sequence[Trajectory], *,
                             split: str, rel_tol: float = 0.1) -> tuple[list[MetricRecord], list[dict]]:
    """Recursive forecasts from each run's first state; ``accurate_forecast_steps``
    counts steps until the absolute error exceeds ``rel_tol`` times the state range."""
    from ..dynamics.discrete import DiscreteMapSimulator

    per, steps = [], []
    for tr in trajectories:
        obs = tr.matrix(system.states)
        res = DiscreteMapSimulator().rollout(system, obs[0], len(obs) - 1)
        rec: dict[str, Any] = {"trajectory_id": tr.group_id, "status": res.status,
                               "reason": res.reason}
        if res.ok:
            rec.update(_score(tr, res.y, system.states))
            scale = np.maximum(np.ptp(obs, axis=0), 1e-12)
            bad = np.flatnonzero(np.any(np.abs(res.y - obs) > rel_tol * scale, axis=1))
            rec["accurate_forecast_steps"] = int(bad[0]) if bad.size else len(obs) - 1
            steps.append(rec["accurate_forecast_steps"])
        per.append(rec)
    extra = {"accurate_forecast_steps": float(np.mean(steps)) if steps else None}
    return _aggregate(per, len(trajectories), split, extra), per


def delay_rollout_metrics(system: EquationSystem, trajectories: Sequence[Trajectory], *,
                          split: str, tau: float, dt: float | None = None
                          ) -> tuple[list[MetricRecord], list[dict]]:
    """Simulate with constant history equal to each run's first observed state."""
    from ..dynamics.discrete import DelaySimulator

    per = []
    for tr in trajectories:
        obs = tr.matrix(system.states)
        step = dt or float(np.min(np.diff(tr.t))) / 10
        res = DelaySimulator(tau=tau, dt=step).rollout(system, obs[0], tr.t)
        rec: dict[str, Any] = {"trajectory_id": tr.group_id, "status": res.status,
                               "reason": res.reason}
        if res.ok:
            rec.update(_score(tr, res.y, system.states))
        per.append(rec)
    return _aggregate(per, len(trajectories), split), per
