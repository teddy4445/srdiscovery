"""Dual tabular–graph candidate objective (after Lazebnik & Liberzon, table-to-graph SR).

For a candidate PDE right-hand side ``u_t = f(u, u_x, u_xx, x)`` the objective
simulates every run in its partition from the observed initial field, aligns
the simulated and measured nodes by stable node order, and combines named
terms (weights configurable; a zero weight disables a term):

* ``raw`` – NMSE between simulated and measured fields;
* ``derivative`` – NMSE between ``f`` and the finite-difference ``u_t`` (the
  tabular objective);
* ``node`` – mean squared difference of frozen-encoder node embeddings,
  normalised by the measured embedding energy;
* ``mmd`` – RBF-kernel MMD² between simulated and measured embeddings;
* ``symm`` – declared symmetry violation (``general.symmetry_violation``; e.g.
  translation ``time_shift`` on ``x``, reflection ``even`` in ``u_x``);
* ``bc`` – boundary / initial-condition residual: NMSE on boundary nodes (first and last
  grid point) and the initial window (first ``ic_window`` of the times);
* ``constants`` – l0 count of numeric constants (``lambda_0 ||c||_0``);
* ``parsimony * complexity``.

``extra`` names additional observed fields (e.g. distractor features) that are
search inputs; rollouts receive them as exogenous fields interpolated in time.

Failed rollouts are invalid candidates with status ``diverged`` and a reason.
Simulator calls and graph-scoring time are reported as resources.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..data.fields import RunField
from ..dynamics.discrete import PDE1DSimulator, spatial_derivatives
from ..expressions.ast import Expr
from ..expressions.evaluate import evaluate
from ..expressions.models import EquationModel, EquationSystem
from ..search.protocol import ScoreBreakdown, ScoringContext
from .builders import SpatiotemporalGraph
from .encoder import FrozenGraphEncoder, mmd_rbf

PDE_VARIABLES = ("u", "u_x", "u_xx", "x")


def node_features(U: np.ndarray, dx: float, bc: str) -> np.ndarray:
    ux, uxx = spatial_derivatives(U, dx, bc)
    return np.column_stack([U.ravel(), ux.ravel(), uxx.ravel()])


def time_derivative(U: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.gradient(U, t, axis=0, edge_order=2)


def boundary_mask(shape: tuple, ic_window: float = 0.1) -> np.ndarray:
    """Boundary nodes (first/last grid point) and the initial window of a ``[t, x]`` field."""
    m = np.zeros(shape, bool)
    m[:, 0] = m[:, -1] = True
    m[:max(1, int(round(ic_window * shape[0]))), :] = True
    return m


def pde_system(expr: Expr, extra: tuple = ()) -> EquationSystem:
    return EquationSystem(("u",), {"u": EquationModel(expr, "u", PDE_VARIABLES + tuple(extra),
                                                      model_form="pde_rhs")},
                          model_form="pde_rhs", exogenous=("u_x", "u_xx", "x", *extra))


@dataclass
class DualRepresentationObjective:
    runs: list[RunField]
    graph: SpatiotemporalGraph
    encoder: FrozenGraphEncoder | None
    dx: float
    bc: str
    weights: dict = field(default_factory=lambda: {"raw": 1.0, "derivative": 1.0, "node": 1.0,
                                                   "mmd": 1.0})
    parsimony: float = 1e-3
    extra: tuple = ()
    symmetries: list = field(default_factory=list)
    ic_window: float = 0.1
    max_rhs_evals: int | None = 20000
    objective_id: str = "dual_representation/v1"
    simulator_calls: int = 0
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.U_obs = [r.values["u"] for r in self.runs]
        self.ut_obs = [time_derivative(U, r.t) for U, r in zip(self.U_obs, self.runs)]
        X = np.vstack([node_features(U, self.dx, self.bc) for U in self.U_obs])
        self.Z_obs = self.encoder.encode(self.graph, X) if self.encoder is not None else None

    def _needs_graph(self) -> bool:
        return self.weights.get("node", 0) > 0 or self.weights.get("mmd", 0) > 0

    def score(self, equation: Expr, context: ScoringContext | None = None) -> ScoreBreakdown:
        key = equation.key()
        if key in self._cache:
            return self._cache[key]
        t0 = time.perf_counter()
        cx = equation.complexity(context.grammar if context else None)
        sys_ = pde_system(equation, tuple(self.extra))
        der_err, raw_err, bc_err, sims, sym_b = [], [], [], [], []
        for r, U, ut in zip(self.runs, self.U_obs, self.ut_obs):
            ux, uxx = spatial_derivatives(U, self.dx, self.bc)
            bind = {"u": U.ravel(), "u_x": ux.ravel(), "u_xx": uxx.ravel(),
                    "x": np.tile(r.grid, len(r.t)),
                    **{e: r.values[e].ravel() for e in self.extra}}
            sym_b.append(bind)
            with np.errstate(all="ignore"):
                f = (np.asarray(evaluate(equation, bind), float) * np.ones(U.size)).reshape(
                    U.shape)
            if not np.all(np.isfinite(f)):
                return self._remember(key, self._invalid("invalid_nonfinite", "nonfinite RHS", cx,
                                                         t0))
            der_err.append(np.mean((f - ut) ** 2) / max(np.var(ut), 1e-12))
            if (self.weights.get("raw", 0) > 0 or self._needs_graph()
                    or self.weights.get("bc", 0) > 0):
                sim = PDE1DSimulator(dx=self.dx, bc=self.bc, grid=r.grid, rtol=1e-5, atol=1e-7,
                                     max_rhs_evals=self.max_rhs_evals)
                res = sim.rollout(sys_, U[0], r.t,
                                  {e: r.values[e] for e in self.extra} or None)
                self.simulator_calls += 1
                if not res.ok:
                    return self._remember(key, self._invalid(
                        "diverged", f"rollout failed on run {r.run}: {res.status} {res.reason}",
                        cx, t0))
                sims.append(res.y)
                raw_err.append(np.mean((res.y - U) ** 2) / max(np.var(U), 1e-12))
                bm = boundary_mask(U.shape, self.ic_window)
                bc_err.append(np.mean((res.y[bm] - U[bm]) ** 2) / max(np.var(U), 1e-12))
        terms = {"derivative": float(np.mean(der_err)), "complexity": cx,
                 "constants": float(len(equation.constants()))}
        if raw_err:
            terms["raw"] = float(np.mean(raw_err))
            terms["bc"] = float(np.mean(bc_err))
        if self.symmetries:
            from .general import symmetry_violation

            allb = {k: np.concatenate([b[k] for b in sym_b]) for k in sym_b[0]}
            sv = symmetry_violation(equation, allb, self.symmetries)
            if sv is not None:
                terms["symm"] = sv
        tg = 0.0
        if self._needs_graph() and self.encoder is not None:
            g0 = time.perf_counter()
            Xs = np.vstack([node_features(S, self.dx, self.bc) for S in sims])
            Z = self.encoder.encode(self.graph, Xs)
            terms["node"] = float(np.mean((Z - self.Z_obs) ** 2) / max(np.mean(self.Z_obs ** 2),
                                                                        1e-12))
            terms["mmd"] = mmd_rbf(Z, self.Z_obs)
            tg = time.perf_counter() - g0
        err = sum(self.weights.get(k, 0.0) * terms.get(k, 0.0)
                  for k in ("raw", "derivative", "node", "mmd", "symm", "bc"))
        terms["nmse"] = float(err)
        pen = self.parsimony * cx + self.weights.get("constants", 0.0) * terms["constants"]
        terms["parsimony_penalty"] = pen
        sb = ScoreBreakdown(err + pen, terms=terms, resources={
            "evaluations": 1, "simulator_calls": len(sims), "graph_seconds": round(tg, 5),
            "seconds": round(time.perf_counter() - t0, 5)})
        return self._remember(key, sb)

    def _remember(self, key, sb):
        self._cache[key] = sb
        return sb

    def _invalid(self, status, reason, cx, t0):
        return ScoreBreakdown(float("inf"), status, {"complexity": cx}, [status],
                              {"evaluations": 1, "seconds": time.perf_counter() - t0}, reason)
