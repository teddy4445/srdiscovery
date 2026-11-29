"""ODE rollout with explicit solver settings and failure tracking."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..expressions.models import EquationSystem

SOLVERS = ("RK45", "DOP853", "LSODA", "Radau", "BDF")


@dataclass(frozen=True)
class SimulationContext:
    """Initial conditions, evaluation grid and solver tolerances for one rollout."""

    y0: Sequence[float]
    t_eval: np.ndarray
    method: str = "RK45"
    rtol: float = 1e-8
    atol: float = 1e-10
    divergence_threshold: float = 1e8
    max_step: float = np.inf

    def __post_init__(self) -> None:
        if self.method not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}")
        t = np.asarray(self.t_eval, dtype=float)
        if t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0):
            raise ValueError("t_eval must be strictly increasing with >= 2 points")

    def to_dict(self) -> dict:
        return {"method": self.method, "rtol": self.rtol, "atol": self.atol,
                "divergence_threshold": self.divergence_threshold,
                "max_step": None if not np.isfinite(self.max_step) else self.max_step}


@dataclass
class SimulationResult:
    t: np.ndarray
    y: np.ndarray  # [time, state]; NaN after a failure
    status: str  # "ok" | "diverged" | "solver_failed" | "nonfinite_rhs"
    reason: str | None = None
    nfev: int = 0
    info: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok"


class Simulator:
    """Integrates an ``EquationSystem`` with ``scipy.integrate.solve_ivp``."""

    def rollout(self, model: EquationSystem, context: SimulationContext) -> SimulationResult:
        from scipy.integrate import solve_ivp

        t_eval = np.asarray(context.t_eval, dtype=float)
        n_t, n_s = len(t_eval), len(model.states)
        y_nan = np.full((n_t, n_s), np.nan)
        state = {"nonfinite": False}

        def rhs(t, y):
            with np.errstate(all="ignore"):
                d = model.rhs(t, y)
            if not np.all(np.isfinite(d)):
                state["nonfinite"] = True
                return np.zeros_like(d)
            return d

        def blowup(t, y):
            return context.divergence_threshold - float(np.max(np.abs(y)))

        blowup.terminal = True  # type: ignore[attr-defined]

        def nonfinite_event(t, y):
            return -1.0 if state["nonfinite"] else 1.0

        nonfinite_event.terminal = True  # type: ignore[attr-defined]
        try:
            sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), np.asarray(context.y0, float),
                            method=context.method, t_eval=t_eval, rtol=context.rtol,
                            atol=context.atol, max_step=context.max_step,
                            events=[blowup, nonfinite_event])
        except Exception as exc:  # pragma: no cover - defensive
            return SimulationResult(t_eval, y_nan, "solver_failed", f"{type(exc).__name__}: {exc}")
        y = y_nan.copy()
        k = sol.y.shape[1]
        y[:k] = sol.y.T
        if state["nonfinite"]:
            return SimulationResult(t_eval, y, "nonfinite_rhs", "right-hand side became nonfinite",
                                    int(sol.nfev))
        if sol.status == 1 or k < n_t:
            if len(sol.t_events[0]):
                return SimulationResult(t_eval, y, "diverged",
                                        f"|state| exceeded {context.divergence_threshold:g} at "
                                        f"t={float(sol.t_events[0][0]):.4g}", int(sol.nfev))
            return SimulationResult(t_eval, y, "solver_failed", sol.message, int(sol.nfev))
        if sol.status < 0:
            return SimulationResult(t_eval, y, "solver_failed", sol.message, int(sol.nfev))
        return SimulationResult(t_eval, y, "ok", None, int(sol.nfev))
