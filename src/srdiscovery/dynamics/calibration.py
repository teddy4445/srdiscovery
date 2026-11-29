"""Bounded multi-start coefficient calibration against trajectories."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from ..data.schema import Trajectory
from ..expressions.models import EquationSystem
from .simulators import SimulationContext, Simulator


@dataclass
class CalibrationResult:
    model: EquationSystem
    status: str  # "improved" | "unchanged" | "failed" | "no_parameters"
    initial_cost: float
    final_cost: float
    n_starts: int
    nfev: int
    parameters: dict[str, float] = field(default_factory=dict)
    parameter_spread: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "initial_cost": self.initial_cost,
            "final_cost": self.final_cost,
            "n_starts": self.n_starts,
            "nfev": self.nfev,
            "parameters": self.parameters,
            "parameter_spread": self.parameter_spread,
        }


def _flat_params(model: EquationSystem) -> list[tuple[str, str, float]]:
    out = []
    for s in model.states:
        for pid, val in model.equations[s].parameters.items():
            out.append((s, pid, val))
    return out


def _with_params(model: EquationSystem, values: Sequence[float]) -> EquationSystem:
    it = iter(values)
    eqs = {}
    for s in model.states:
        eq = model.equations[s]
        n = len(eq.parameters)
        eqs[s] = eq.with_parameters([next(it) for _ in range(n)]) if n else eq
    return replace(model, equations=eqs)


@dataclass
class CoefficientCalibrator:
    """Refit all coefficients by minimising rollout error on training trajectories.

    Bounds are ``[v - span*max(|v|, 1), v + span*max(|v|, 1)]`` around the
    structural-search values. Starts are the search values plus
    ``n_starts - 1`` seeded perturbations. Coefficient spread over starts that
    reach within 1% of the best cost is reported as a sensitivity indicator.
    """

    n_starts: int = 3
    span: float = 2.0
    max_nfev: int = 60
    rtol: float = 1e-6
    atol: float = 1e-8

    def fit(self, model: EquationSystem, trajectories: Sequence[Trajectory], *, seed: int
            ) -> CalibrationResult:
        from scipy.optimize import least_squares

        flat = _flat_params(model)
        if not flat:
            return CalibrationResult(model, "no_parameters", np.nan, np.nan, 0, 0)
        x0 = np.array([v for _, _, v in flat])
        width = self.span * np.maximum(np.abs(x0), 1.0)
        lo, hi = x0 - width, x0 + width
        sim = Simulator()
        scales = {s: max(float(np.std(np.concatenate([tr.states[s] for tr in trajectories]))), 1e-12)
                  for s in model.states}
        nfev = 0

        def resid(theta: np.ndarray) -> np.ndarray:
            nonlocal nfev
            nfev += 1
            m = _with_params(model, theta)
            parts = []
            for tr in trajectories:
                obs = tr.matrix(model.states)
                ctx = SimulationContext(obs[0], tr.t, rtol=self.rtol, atol=self.atol)
                res = sim.rollout(m, ctx)
                r = (res.y - obs) / np.array([scales[s] for s in model.states])
                parts.append(np.where(np.isfinite(r), r, 1e3).ravel())
            return np.concatenate(parts)

        r0 = resid(x0)
        cost0 = float(np.mean(r0 ** 2))
        rng = np.random.default_rng(seed)
        starts = [x0] + [np.clip(x0 + rng.normal(0, 0.2, x0.shape) * np.maximum(np.abs(x0), 1.0), lo, hi)
                         for _ in range(self.n_starts - 1)]
        sols = []
        for s0 in starts:
            try:
                sol = least_squares(resid, s0, bounds=(lo, hi), max_nfev=self.max_nfev)
                sols.append((float(np.mean(sol.fun ** 2)), sol.x))
            except Exception:  # pragma: no cover - defensive
                continue
        if not sols:
            return CalibrationResult(model, "failed", cost0, cost0, len(starts), nfev)
        sols.sort(key=lambda t: t[0])
        best_cost, best_x = sols[0]
        good = np.array([x for c, x in sols if c <= best_cost * 1.01 + 1e-15])
        names = [f"{s}.{pid}" for s, pid, _ in flat]
        spread = {n: float(np.ptp(good[:, i])) for i, n in enumerate(names)}
        if best_cost >= cost0:
            return CalibrationResult(model, "unchanged", cost0, cost0, len(starts), nfev,
                                     dict(zip(names, x0.tolist())), spread)
        new = _with_params(model, best_x)
        return CalibrationResult(new, "improved", cost0, best_cost, len(starts), nfev,
                                 dict(zip(names, best_x.tolist())), spread)
