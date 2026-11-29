"""Symbolic PINN (PINN-SR; after Chen, Liu & Sun, Nat. Commun. 12, 6136, 2021), CPU autograd.

A physics-informed network ``u_theta(t, [x,] run)`` is fitted to the observed field or
trajectories while a sparse coefficient vector ``xi`` over a candidate library
``Theta`` (polynomials up to ``degree`` of the state, its spatial derivatives and the
declared exogenous inputs) makes the residual ``u_t - Theta(u, ...) xi`` small:

    loss = data NMSE + w_phys * residual NMSE + l1 * ||xi||_1

Derivatives come from automatic differentiation of the network, not from finite
differences, which is the method's point for noisy, sparse data. After the joint phase,
sequential thresholded least squares on the network's derivatives traces a sparsity path;
each support becomes one candidate equation.

Available through the graph workflow (``engine: pinn_sr``) for PDE and trajectory
modes, where field coordinates are known. As a generic engine it refuses tabular
problems (no coordinates to differentiate).
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass

import numpy as np

from ... import nn
from ...expressions.ast import Call, Const, Expr, Var
from ..objectives import ErrorComplexityObjective
from ..protocol import (
    BackendCapabilities,
    Candidate,
    CandidateSet,
    ScoringContext,
    SearchBudget,
    SearchProblem,
)


@dataclass
class PINNSRConfig:
    hidden: int = 32
    layers: int = 3
    degree: int = 2
    steps_data: int = 1500
    steps_joint: int = 2000
    lr: float = 0.005
    w_phys: float = 1.0
    l1: float = 1e-4
    thresholds: tuple = (0.02, 0.05, 0.1, 0.2, 0.5)
    max_points: int = 3000
    parsimony: float = 1e-3
    seed_offset: int = 0


def library(base: list[str], degree: int) -> list[tuple[str, ...]]:
    """Monomials (tuples of base names, sorted) up to ``degree``, including ``()``."""
    terms = [()]
    for d in range(1, degree + 1):
        terms += list(itertools.combinations_with_replacement(base, d))
    return terms


def term_expr(term: tuple[str, ...]) -> Expr | None:
    e = None
    for v in term:
        e = Var(v) if e is None else Call("mul", (e, Var(v)))
    return e


def coeffs_expr(terms, xi, tol=0.0) -> Expr:
    out = None
    for t, c in zip(terms, xi):
        if abs(c) <= tol or c == 0.0:
            continue
        te = term_expr(t)
        piece = Const(float(c)) if te is None else Call("mul", (Const(float(c)), te))
        out = piece if out is None else Call("add", (out, piece))
    return out if out is not None else Const(0.0)


def _stlsq(Theta, y, thr, iters=10, ridge=1e-3):
    """Sequential thresholded ridge regression on standardised columns (as PySINDy's
    STLSQ with ``alpha``); ``thr`` applies to standardised coefficients."""
    const = np.all(Theta == Theta[0], axis=0)
    scale = np.where(const, 1.0, np.maximum(np.std(Theta, axis=0), 1e-12))
    A = Theta / scale
    ys = float(np.std(y)) or 1.0
    b = y / ys

    def solve(cols):
        Ac = A[:, cols]
        return np.linalg.solve(Ac.T @ Ac / len(b) + ridge * np.eye(cols.sum()), Ac.T @ b / len(b))

    keep = np.ones(A.shape[1], bool)
    w = np.zeros(A.shape[1])
    w[keep] = solve(keep)
    for _ in range(iters):
        new = keep & (np.abs(w) >= thr)
        if not new.any():
            w[:] = 0.0
            break
        w = np.zeros(A.shape[1])
        w[new] = solve(new)
        if np.array_equal(new, keep):
            break
        keep = new
    xi = w * ys / scale
    if keep.any():  # unregularised refit on the final support
        xi = np.zeros(A.shape[1])
        xi[keep] = np.linalg.lstsq(Theta[:, keep], y, rcond=None)[0]
    return xi


def pinn_sr(coords: np.ndarray, run_index: np.ndarray, n_runs: int, u_obs: np.ndarray,
            exo: dict[str, np.ndarray], *, spatial: bool, state: str,
            config: PINNSRConfig | None = None, seed: int = 0) -> dict:
    """Fit PINN-SR. ``coords``: ``[n, 1]`` (t) or ``[n, 2]`` (t, x); ``u_obs``: observed
    state; ``exo``: exogenous inputs at the same points. Returns the network-based
    library matrix, time derivative, the term list and a sparsity path of coefficient
    vectors."""
    import autograd.numpy as anp
    from autograd import elementwise_grad

    cfg = config or PINNSRConfig()
    rng = np.random.default_rng([seed, cfg.seed_offset, 7])
    n = len(u_obs)
    idx = np.arange(n) if n <= cfg.max_points else np.sort(rng.choice(n, cfg.max_points,
                                                                       replace=False))
    C = coords[idx]
    lo, hi = C.min(0), C.max(0)
    span = np.where(hi > lo, hi - lo, 1.0)
    Cs = (C - lo) / span * 2 - 1
    R = np.eye(n_runs)[run_index[idx]]
    u_mu, u_sd = float(np.mean(u_obs)), float(np.std(u_obs)) or 1.0
    U = (u_obs[idx] - u_mu) / u_sd
    E = {k: v[idx] for k, v in exo.items()}
    base = [state] + ([f"{state}_x", f"{state}_xx"] if spatial else []) + sorted(E)
    terms = library(base, cfg.degree)
    width_in = C.shape[1] + n_runs
    p = nn.init_dense(rng, [width_in] + [cfg.hidden] * cfg.layers + [1])
    p["xi"] = np.zeros(len(terms))

    def net(q, t, x=None):
        cols = [t[:, None]] + ([x[:, None]] if x is not None else []) + [R]
        h = anp.concatenate(cols, axis=1)
        return nn.mlp(q, h, cfg.layers + 1)[:, 0] * u_sd + u_mu

    t_s = Cs[:, 0]
    x_s = Cs[:, 1] if spatial else None
    dt_scale = 2 / span[0]
    dx_scale = 2 / span[1] if spatial else None

    def features(q):
        if spatial:
            f = lambda t, x: net(q, t, x)  # noqa: E731
            u = f(t_s, x_s)
            ut = elementwise_grad(f, 0)(t_s, x_s) * dt_scale
            ux = elementwise_grad(f, 1)(t_s, x_s) * dx_scale
            uxx = elementwise_grad(elementwise_grad(f, 1), 1)(t_s, x_s) * dx_scale ** 2
            vals = {state: u, f"{state}_x": ux, f"{state}_xx": uxx, **E}
        else:
            f = lambda t: net(q, t)  # noqa: E731
            u = f(t_s)
            ut = elementwise_grad(f)(t_s) * dt_scale
            vals = {state: u, **E}
        cols = []
        for term in terms:
            c = anp.ones(len(t_s))
            for v in term:
                c = c * vals[v]
            cols.append(c)
        return u, ut, anp.stack(cols, axis=1)

    def data_loss(q):
        u = (net(q, t_s, x_s) - u_mu) / u_sd
        return anp.mean((u - U) ** 2)

    def joint_loss(q):
        u, ut, Th = features(q)
        res = ut - anp.dot(Th, q["xi"])
        return (anp.mean(((u - u_mu) / u_sd - U) ** 2)
                + cfg.w_phys * anp.mean(res ** 2) / (anp.mean(ut ** 2) + 1e-12)
                + cfg.l1 * anp.sum(anp.abs(q["xi"])))

    t0 = time.perf_counter()
    p, h1 = nn.adam(data_loss, p, steps=cfg.steps_data, lr=cfg.lr)
    # initialise xi by least squares on the pretrained network's derivatives
    _, ut0, Th0 = features(p)
    p["xi"] = np.linalg.lstsq(np.asarray(Th0), np.asarray(ut0), rcond=None)[0]
    p, h2 = nn.adam(joint_loss, p, steps=cfg.steps_joint, lr=cfg.lr)
    _, ut, Th = features(p)
    Th, ut = np.asarray(Th), np.asarray(ut)
    path = [(thr, _stlsq(Th, ut, thr)) for thr in cfg.thresholds]
    return {"terms": terms, "Theta": Th, "u_t": ut, "path": path, "xi_joint": np.asarray(p["xi"]),
            "history": {"data": float(h1[-1]) if h1 else None,
                        "joint": float(h2[-1]) if h2 else None},
            "seconds": round(time.perf_counter() - t0, 2), "n_points": len(idx)}


def candidate_set(problem: SearchProblem, fit: dict, *, parsimony: float = 1e-3,
                  budget: SearchBudget | None = None) -> CandidateSet:
    """Candidates from the PINN-SR sparsity path, scored on the problem's (finite-
    difference) training labels like every other engine."""
    ev = ErrorComplexityObjective(parsimony=parsimony)
    ctx = ScoringContext(problem.train, problem.y_train, "train", problem.grammar, problem)
    cands = {}
    trace = []
    for thr, xi in fit["path"] + [("joint", fit["xi_joint"])]:
        expr = coeffs_expr(fit["terms"], xi)
        missing = {v for t, c in zip(fit["terms"], xi) if c != 0 for v in t} - set(
            problem.variables)
        trace.append({"threshold": thr, "active_terms": int(np.count_nonzero(xi)),
                      "missing_variables": sorted(missing)})
        if missing:
            continue
        c = Candidate(expr, ev.score(expr, ctx), expr.complexity(problem.grammar),
                      raw=f"PINN-SR(threshold={thr})", origin="pinn_sr")
        cands.setdefault(c.key, c)
    ordered = sorted(cands.values(), key=lambda x: (x.train.total, x.complexity, x.key))
    return CandidateSet(candidates=ordered, engine="pinn_sr",
                        termination_reason="sparsity_path_complete",
                        budget=budget or SearchBudget(max_generations=None),
                        budget_used={"evaluations": len(trace), "seconds": fit["seconds"]},
                        coupling_mode="native_fit",
                        trace=[{"path": trace, "history": fit["history"],
                                "n_collocation": fit["n_points"]}])


class PINNSR:
    """Registry entry; the fit itself needs coordinates and runs through the graph
    workflow (``workflows.graph``), which calls ``pinn_sr`` directly."""

    engine_id = "pinn_sr"

    def __init__(self, **options) -> None:
        if "thresholds" in options:
            options["thresholds"] = tuple(options["thresholds"])
        self.config = PINNSRConfig(**options)

    def capabilities(self) -> BackendCapabilities:
        from ..._version import __version__

        return BackendCapabilities(
            engine_id=self.engine_id, version=__version__,
            equation_forms=("pde_rhs", "ode_rhs"), primitives=("add", "mul"),
            constraints=("polynomial_library",), seed_control=True, budget_types=(),
            candidate_callback=False, coupling_modes=("native_fit",), export_support=("json",))

    def search(self, problem, budget=None, *, seed=0, evaluator=None):
        raise ValueError("pinn_sr needs field coordinates; use workflow 'graph' "
                         "(pde or trajectory mode)")
