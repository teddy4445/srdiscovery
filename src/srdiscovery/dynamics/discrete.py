"""Discrete maps, delay equations and 1-D PDE stencils (method of lines).

Each simulator declares its numerical conventions explicitly:

* ``DiscreteMapSimulator`` – ``x[k+1] = f(x[k])``;
* ``DelaySimulator`` – fixed-step RK4 with linear interpolation of the
  delayed state from a declared history (method of steps). Delayed variables
  are named ``<state>_lag`` in the equations;
* ``PDE1DSimulator`` – ``u_t = f(u, u_x, u_xx, x)`` on a uniform grid with
  second-order central stencils and declared boundary conditions
  (``periodic``, ``neumann`` zero-flux, or ``dirichlet`` fixed values).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..expressions.evaluate import evaluate
from ..expressions.models import EquationSystem
from .simulators import SimulationResult


@dataclass
class DiscreteMapSimulator:
    divergence_threshold: float = 1e8

    def rollout(self, system: EquationSystem, x0: Sequence[float], n_steps: int) -> SimulationResult:
        states = system.states
        y = np.full((n_steps + 1, len(states)), np.nan)
        y[0] = np.asarray(x0, float)
        for k in range(n_steps):
            b = {s: np.atleast_1d(y[k, i]) for i, s in enumerate(states)}
            with np.errstate(all="ignore"):
                nxt = np.array([float(evaluate(system.equations[s].expression, b)[0])
                                for s in states])
            if not np.all(np.isfinite(nxt)):
                return SimulationResult(np.arange(n_steps + 1), y, "nonfinite_rhs",
                                        f"nonfinite state at step {k + 1}", k + 1)
            if np.max(np.abs(nxt)) > self.divergence_threshold:
                y[k + 1] = nxt
                return SimulationResult(np.arange(n_steps + 1), y, "diverged",
                                        f"|state| exceeded {self.divergence_threshold:g} at step "
                                        f"{k + 1}", k + 1)
            y[k + 1] = nxt
        return SimulationResult(np.arange(n_steps + 1), y, "ok", None, n_steps)


@dataclass
class DelaySimulator:
    """Integrate ``dx/dt = f(x(t), x(t - tau))`` with RK4 on a fixed step ``dt``.

    ``history`` gives the state for ``t <= t0`` as a callable ``h(t) -> array``
    or a constant array.
    """

    tau: float
    dt: float
    divergence_threshold: float = 1e8

    def rollout(self, system: EquationSystem, history: Callable | Sequence[float],
                t_eval: np.ndarray) -> SimulationResult:
        states = system.states
        t_eval = np.asarray(t_eval, float)
        t0, t1 = float(t_eval[0]), float(t_eval[-1])
        if callable(history):
            hist = history
        else:
            h_const = np.asarray(history, float)
            hist = lambda _t: h_const  # noqa: E731
        n = int(np.ceil((t1 - t0) / self.dt))
        grid = t0 + self.dt * np.arange(n + 1)
        Y = np.zeros((n + 1, len(states)))
        Y[0] = np.asarray(hist(t0), float)

        def lagged(t: float) -> np.ndarray:
            tl = t - self.tau
            if tl <= t0:
                return np.asarray(hist(tl), float)
            j = (tl - t0) / self.dt
            i = int(np.floor(j))
            w = j - i
            return Y[i] * (1 - w) + Y[min(i + 1, n)] * w

        def f(t: float, y: np.ndarray) -> np.ndarray:
            lag = lagged(t)
            b = {s: np.atleast_1d(y[i]) for i, s in enumerate(states)}
            b.update({f"{s}_lag": np.atleast_1d(lag[i]) for i, s in enumerate(states)})
            b[system.time_variable] = np.atleast_1d(t)
            with np.errstate(all="ignore"):
                return np.array([float(evaluate(system.equations[s].expression, b)[0])
                                 for s in states])

        for k in range(n):
            t, y = grid[k], Y[k]
            k1 = f(t, y)
            k2 = f(t + self.dt / 2, y + self.dt / 2 * k1)
            k3 = f(t + self.dt / 2, y + self.dt / 2 * k2)
            Y[k + 1] = y + self.dt * (k1 + 2 * k2 + 2 * k3 + f(t + self.dt, y + self.dt * k3)) / 6
            if not np.all(np.isfinite(Y[k + 1])) or np.max(np.abs(Y[k + 1])) > self.divergence_threshold:
                out = np.full((len(t_eval), len(states)), np.nan)
                ok = t_eval <= grid[k]
                out[ok] = np.column_stack([np.interp(t_eval[ok], grid[:k + 1], Y[:k + 1, i])
                                           for i in range(len(states))])
                return SimulationResult(t_eval, out, "diverged",
                                        f"state nonfinite or above threshold at t={grid[k + 1]:.4g}",
                                        4 * (k + 1))
        out = np.column_stack([np.interp(t_eval, grid, Y[:, i]) for i in range(len(states))])
        return SimulationResult(t_eval, out, "ok", None, 4 * n,
                                {"method": "rk4_fixed_step", "dt": self.dt, "tau": self.tau,
                                 "history": "callable" if callable(history) else "constant"})


BOUNDARY_CONDITIONS = ("periodic", "neumann", "dirichlet")


def spatial_derivatives(u: np.ndarray, dx: float, bc: str = "periodic",
                        values: tuple[float, float] = (0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """Second-order central ``u_x`` and ``u_xx`` along the last axis with ghost cells.

    The grid is cell-centred (``x_i = (i + 1/2) dx``): zero-flux Neumann copies
    the edge cell into the ghost cell, Dirichlet reflects about the boundary
    value, periodic wraps around.
    """
    if bc not in BOUNDARY_CONDITIONS:
        raise ValueError(f"bc must be one of {BOUNDARY_CONDITIONS}")
    u = np.asarray(u, float)
    if bc == "periodic":
        left, right = u[..., -1:], u[..., :1]
    elif bc == "neumann":  # zero flux on a cell-centred grid: ghost equals the edge cell
        left, right = u[..., :1], u[..., -1:]
    else:
        left = 2 * values[0] - u[..., :1]
        right = 2 * values[1] - u[..., -1:]
    g = np.concatenate([left, u, right], axis=-1)
    ux = (g[..., 2:] - g[..., :-2]) / (2 * dx)
    uxx = (g[..., 2:] - 2 * g[..., 1:-1] + g[..., :-2]) / dx ** 2
    return ux, uxx


class _RhsBudget(Exception):
    pass


@dataclass
class PDE1DSimulator:
    """Method-of-lines integration of ``u_t = rhs(u, u_x, u_xx, x)``.

    The RHS is an ``EquationSystem`` with one state ``u`` whose
    expression may use variables ``u``, ``u_x``, ``u_xx`` and ``x``.
    """

    dx: float
    bc: str = "periodic"
    bc_values: tuple[float, float] = (0.0, 0.0)
    rtol: float = 1e-6
    atol: float = 1e-8
    divergence_threshold: float = 1e6
    grid: np.ndarray | None = field(default=None, repr=False)
    #: Cap on right-hand-side evaluations per rollout (``None`` = unlimited); a stiff
    #: candidate that exceeds it fails with status ``budget_exceeded``.
    max_rhs_evals: int | None = None

    def rhs_values(self, system: EquationSystem, u: np.ndarray, t: float | None = None,
                   exogenous: dict | None = None) -> np.ndarray:
        ux, uxx = spatial_derivatives(u, self.dx, self.bc, self.bc_values)
        x = self.grid if self.grid is not None else self.dx * np.arange(u.shape[-1])
        b = {"u": u, "u_x": ux, "u_xx": uxx, "x": x}
        if t is not None:
            b["t"] = np.full_like(u, t)
        if exogenous:
            tt, fields = exogenous["t"], exogenous["fields"]
            k = int(np.clip(np.searchsorted(tt, t) - 1, 0, len(tt) - 2)) if len(tt) > 1 else 0
            w = (t - tt[k]) / (tt[k + 1] - tt[k]) if len(tt) > 1 else 0.0
            for name, F in fields.items():
                b[name] = (1 - w) * F[k] + w * F[min(k + 1, len(tt) - 1)]
        with np.errstate(all="ignore"):
            return evaluate(system.equations[system.states[0]].expression, b)

    def rollout(self, system: EquationSystem, u0: np.ndarray, t_eval: np.ndarray,
                exogenous: dict | None = None) -> SimulationResult:
        """``exogenous``: ``{name: [n_t, n_x] array}`` on ``t_eval`` (linear in time),
        for observed covariate fields such as distractor features."""
        from scipy.integrate import solve_ivp

        t_eval = np.asarray(t_eval, float)
        exo = {"t": t_eval, "fields": exogenous} if exogenous else None
        calls = [0]

        def f(t, u):
            calls[0] += 1
            if self.max_rhs_evals is not None and calls[0] > self.max_rhs_evals:
                raise _RhsBudget
            d = self.rhs_values(system, u, t, exo)
            return np.where(np.isfinite(d), d, 0.0)

        def blow(_t, u):
            return self.divergence_threshold - float(np.max(np.abs(u)))

        blow.terminal = True  # type: ignore[attr-defined]
        try:
            sol = solve_ivp(f, (t_eval[0], t_eval[-1]), np.asarray(u0, float), t_eval=t_eval,
                            method="RK45", rtol=self.rtol, atol=self.atol, events=[blow])
        except _RhsBudget:
            return SimulationResult(t_eval, np.full((len(t_eval), len(u0)), np.nan),
                                    "budget_exceeded",
                                    f"more than {self.max_rhs_evals} RHS evaluations (stiff)",
                                    calls[0] - 1, {"bc": self.bc, "dx": self.dx,
                                                   "stencil": "central2"})
        out = np.full((len(t_eval), len(u0)), np.nan)
        out[: sol.y.shape[1]] = sol.y.T
        status = "ok" if sol.y.shape[1] == len(t_eval) and sol.status == 0 else (
            "diverged" if len(sol.t_events[0]) else "solver_failed")
        return SimulationResult(t_eval, out, status, None if status == "ok" else sol.message,
                                int(sol.nfev), {"bc": self.bc, "dx": self.dx,
                                                "stencil": "central2"})


def lagged_series(t: np.ndarray, x: np.ndarray, tau: float,
                  history: Callable | float | None = None) -> np.ndarray:
    """``x(t - tau)`` by linear interpolation within one trajectory; before the
    record starts, ``history`` (constant or callable) is used, else NaN."""
    t, x = np.asarray(t, float), np.asarray(x, float)
    out = np.interp(t - tau, t, x)
    early = (t - tau) < t[0]
    if history is None:
        out[early] = np.nan
    elif callable(history):
        out[early] = [float(history(v)) for v in (t - tau)[early]]
    else:
        out[early] = float(history)
    return out


__all__ = ["BOUNDARY_CONDITIONS", "DelaySimulator", "DiscreteMapSimulator", "PDE1DSimulator",
           "lagged_series", "spatial_derivatives", "Mapping"]
