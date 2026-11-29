"""Dual tabular-graph scoring for functional and ODE/delay/integral problems.

Extends the dual representation beyond 1-D fields. Graphs:

* **functional (tabular)** problems: a k-nearest-neighbour graph over standardised
  inputs within one partition (``FeatureGraph``); the "simulation" of a candidate is its
  prediction on the same inputs;
* **trajectory** problems (one state ``s`` with ``ds/dt = f(s, z)``, where ``z`` are the
  other observed columns, teacher-forced): a temporal chain per run; the simulation
  integrates ``ds/dt = f(s, z(t))`` for all runs at once from the observed initial values
  with RK4 on the shared observation grid (``z`` linearly interpolated).

Physics regularisers and post-hoc physical-consistency checks:

* ``symmetry_violation`` - declared invariances checked on the candidate expression:
  ``time_shift`` (no explicit dependence on a time variable), ``odd``/``even`` in a
  variable; mean squared change relative to the candidate's variance;
* ``bc_ic_residual`` - trajectory problems: simulated vs observed state over the initial
  window (first ``ic_window`` fraction of each run), normalised by the state's variance.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from ..expressions.ast import Expr
from ..expressions.evaluate import evaluate
from ..search.protocol import ScoreBreakdown, ScoringContext
from .encoder import mmd_rbf

SYMMETRY_KINDS = ("time_shift", "odd", "even")


@dataclass
class FeatureGraph:
    """Graph interface used by the encoders (``normalized``, ``temporal_pairs``,
    ``fingerprint``) for non-field data."""

    node_ids: np.ndarray
    adjacency: sparse.csr_matrix
    pairs: tuple[np.ndarray, np.ndarray] = field(
        default_factory=lambda: (np.zeros(0, int), np.zeros(0, int)))

    def normalized(self) -> sparse.csr_matrix:
        A = self.adjacency + sparse.eye(self.adjacency.shape[0], format="csr")
        d = np.asarray(A.sum(1)).ravel()
        Dm = sparse.diags(1.0 / np.sqrt(d))
        return (Dm @ A @ Dm).tocsr()

    def temporal_pairs(self):
        return self.pairs

    def fingerprint(self) -> str:
        h = hashlib.sha256("\x00".join(map(str, self.node_ids.tolist())).encode())
        h.update(np.asarray(self.adjacency.indices).tobytes())
        return h.hexdigest()[:16]


def knn_graph(X: np.ndarray, node_ids, k: int = 4) -> FeatureGraph:
    from scipy.spatial import cKDTree

    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
    k = min(k, len(Z) - 1)
    _, nb = cKDTree(Z).query(Z, k=k + 1)
    rows = np.repeat(np.arange(len(Z)), k)
    cols = nb[:, 1:].ravel()
    A = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(Z), len(Z)))
    return FeatureGraph(np.asarray(node_ids), ((A + A.T) > 0).astype(float).tocsr())


def chain_graph(run_ids: np.ndarray, node_ids, hops: int = 2) -> FeatureGraph:
    """Temporal chain within each run (rows already ordered by run then time)."""
    n = len(run_ids)
    rows, cols, pa, pb = [], [], [], []
    for h in range(1, hops + 1):
        same = run_ids[h:] == run_ids[:-h]
        i = np.flatnonzero(same)
        rows += i.tolist()
        cols += (i + h).tolist()
        if h == 1:
            pa, pb = i, i + 1
    A = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return FeatureGraph(np.asarray(node_ids), ((A + A.T) > 0).astype(float).tocsr(),
                        (np.asarray(pa, int), np.asarray(pb, int)))


def symmetry_violation(expr: Expr, bindings: dict, symmetries: list[dict]) -> float | None:
    """Mean relative violation of declared invariances (0 = satisfied)."""
    if not symmetries:
        return None
    with np.errstate(all="ignore"):
        base = np.asarray(evaluate(expr, bindings), float) * np.ones(len(next(iter(
            bindings.values()))))
    scale = max(float(np.nanvar(base)), 1e-12)
    out = []
    for s in symmetries:
        kind, var = s["kind"], s.get("variable")
        if kind not in SYMMETRY_KINDS:
            raise ValueError(f"symmetry kind must be one of {SYMMETRY_KINDS}")
        if var not in bindings:
            continue
        b = dict(bindings)
        if kind == "time_shift":
            v = b[var]
            b[var] = v + float(s.get("shift", 0.1)) * (np.nanmax(v) - np.nanmin(v) or 1.0)
            ref = base
        else:
            b[var] = -b[var]
            ref = -base if kind == "odd" else base
        with np.errstate(all="ignore"):
            new = np.asarray(evaluate(expr, b), float) * np.ones_like(base)
        ok = np.isfinite(new) & np.isfinite(ref)
        out.append(float(np.mean((new[ok] - ref[ok]) ** 2) / scale) if ok.any() else 1.0)
    return float(np.mean(out)) if out else None


@dataclass
class SeriesBatch:
    """Runs of one state on a shared time grid: ``S``/``dS`` are ``[n_runs, n_t]`` and
    ``Z`` maps every other observed column to ``[n_runs, n_t]`` (teacher-forced)."""

    runs: list[str]
    t: np.ndarray
    S: np.ndarray
    dS: np.ndarray
    Z: dict

    def flat(self) -> dict:
        return {k: v.ravel() for k, v in self.Z.items()}


def series_batch(obs, state: str, features: list[str], rows: np.ndarray) -> SeriesBatch:
    """Build a ``SeriesBatch`` from trajectory rows (runs must share a time grid)."""
    tcol = obs.columns[obs.time]
    runs = sorted(set(obs.group_ids[rows].tolist()))
    S, Z, grid = [], {f: [] for f in features}, None
    for r in runs:
        m = np.flatnonzero(rows & (obs.group_ids == r))
        m = m[np.argsort(tcol[m])]
        if grid is None:
            grid = tcol[m]
        elif len(tcol[m]) != len(grid) or not np.allclose(tcol[m], grid):
            raise ValueError("graph trajectory scoring needs runs on a shared time grid")
        S.append(obs.columns[state][m])
        for f in features:
            Z[f].append(obs.columns[f][m])
    S = np.array(S)
    return SeriesBatch(runs, grid, S, np.gradient(S, grid, axis=1, edge_order=2),
                       {k: np.array(v) for k, v in Z.items()})


def simulate_batch(expr: Expr, b: SeriesBatch, state: str, *, max_abs: float = 1e8):
    """RK4 on the observation grid for ``ds/dt = f(s, z(t))`` for all runs at once from the
    observed initial values (``z`` linearly interpolated at half steps). Returns
    ``(S_hat, ok)``; a run that leaves ``|s| < max_abs`` or turns non-finite fails all."""
    t, (n_r, n_t) = b.t, b.S.shape
    out = np.empty((n_r, n_t))
    out[:, 0] = b.S[:, 0]
    ones = np.ones(n_r)

    def f(sv, k, w):
        bind = {state: sv}
        for name, v in b.Z.items():
            bind[name] = v[:, k] if w == 0 else (1 - w) * v[:, k] + w * v[:, min(k + 1, n_t - 1)]
        return np.asarray(evaluate(expr, bind), float) * ones

    with np.errstate(all="ignore"):
        for k in range(n_t - 1):
            h = t[k + 1] - t[k]
            y = out[:, k]
            k1 = f(y, k, 0.0)
            k2 = f(y + 0.5 * h * k1, k, 0.5)
            k3 = f(y + 0.5 * h * k2, k, 0.5)
            k4 = f(y + h * k3, k, 1.0)
            out[:, k + 1] = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if not np.all(np.isfinite(out[:, k + 1])) or np.max(np.abs(out[:, k + 1])) > max_abs:
                out[:, k + 1:] = np.nan
                return out, False
    return out, True


def _nmse(a, b, axis=None):
    return float(np.mean(np.mean((a - b) ** 2, axis=axis) / np.maximum(np.var(b, axis=axis),
                                                                        1e-12)))


@dataclass
class GeneralDualObjective:
    """In-search objective for functional (``mode="tabular"``) or trajectory
    (``mode="trajectory"``) problems. Terms (weights; zero disables): ``raw`` (rollout
    NMSE, or prediction NMSE for tabular), ``derivative`` (RHS vs finite-difference
    derivative), ``node``/``mmd`` (frozen-encoder latent alignment), ``symm`` (declared
    symmetry violation), ``bc`` (initial-window residual, trajectory), ``constants``
    (l0 count of constants); plus ``parsimony * complexity``."""

    mode: str
    graph: FeatureGraph
    encoder: object | None
    features: list[str]
    target: str
    weights: dict
    bindings: dict | None = None   # tabular
    y: np.ndarray | None = None    # tabular
    batch: SeriesBatch | None = None  # trajectory
    symmetries: list = field(default_factory=list)
    ic_window: float = 0.1
    parsimony: float = 1e-3
    objective_id: str = "dual_representation_general/v1"
    simulator_calls: int = 0
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.mode not in ("tabular", "trajectory"):
            raise ValueError("mode must be 'tabular' or 'trajectory'")
        self.X_obs = self.node_features(None)
        self.Z_obs = self.encoder.encode(self.graph, self.X_obs) if self.encoder else None

    def node_features(self, sim) -> np.ndarray:
        if self.mode == "tabular":
            yv = self.y if sim is None else sim
            return np.column_stack([self.bindings[f] for f in self.features] + [yv])
        b = self.batch
        S, dS = (b.S, b.dS) if sim is None else sim
        return np.column_stack([S.ravel(), dS.ravel()] + [b.Z[f].ravel() for f in self.features])

    def _uses_graph(self) -> bool:
        return self.encoder is not None and (self.weights.get("node", 0) > 0
                                             or self.weights.get("mmd", 0) > 0)

    def score(self, equation: Expr, context: ScoringContext | None = None) -> ScoreBreakdown:
        key = equation.key()
        if key in self._cache:
            return self._cache[key]
        t0 = time.perf_counter()
        cx = equation.complexity(context.grammar if context else None)
        terms: dict = {"complexity": cx, "constants": float(len(equation.constants()))}
        sims = None
        if self.mode == "tabular":
            with np.errstate(all="ignore"):
                pred = np.asarray(evaluate(equation, self.bindings), float) * np.ones(len(self.y))
            if not np.all(np.isfinite(pred)):
                return self._bad("invalid_nonfinite", "nonfinite prediction", cx, t0, key)
            terms["raw"] = _nmse(pred, self.y)
            terms["derivative"] = 0.0
            sims = pred
            sym_b = self.bindings
        else:
            b = self.batch
            fb = {self.target: b.S.ravel(), **b.flat()}
            with np.errstate(all="ignore"):
                f = (np.asarray(evaluate(equation, fb), float) * np.ones(b.S.size)).reshape(
                    b.S.shape)
            if not np.all(np.isfinite(f)):
                return self._bad("invalid_nonfinite", "nonfinite RHS", cx, t0, key)
            terms["derivative"] = _nmse(f, b.dS, axis=1)
            if (self.weights.get("raw", 0) > 0 or self._uses_graph()
                    or self.weights.get("bc", 0) > 0):
                Sh, ok = simulate_batch(equation, b, self.target)
                self.simulator_calls += 1
                if not ok:
                    return self._bad("diverged", "rollout diverged", cx, t0, key)
                terms["raw"] = _nmse(Sh, b.S, axis=1)
                w = max(2, int(round(self.ic_window * len(b.t))))
                terms["bc"] = float(np.mean(np.mean((Sh[:, :w] - b.S[:, :w]) ** 2, axis=1)
                                            / np.maximum(np.var(b.S, axis=1), 1e-12)))
                with np.errstate(all="ignore"):
                    dSh = (np.asarray(evaluate(equation, {self.target: Sh.ravel(), **b.flat()}),
                                      float) * np.ones(b.S.size)).reshape(b.S.shape)
                sims = (Sh, np.where(np.isfinite(dSh), dSh, 0.0))
            sym_b = fb
        sv = symmetry_violation(equation, sym_b, self.symmetries)
        if sv is not None:
            terms["symm"] = sv
        if self._uses_graph() and sims is not None:
            Z = self.encoder.encode(self.graph, self.node_features(sims))
            terms["node"] = float(np.mean((Z - self.Z_obs) ** 2)
                                  / max(np.mean(self.Z_obs ** 2), 1e-12))
            terms["mmd"] = mmd_rbf(Z, self.Z_obs)
        err = sum(self.weights.get(k, 0.0) * terms.get(k, 0.0)
                  for k in ("raw", "derivative", "node", "mmd", "symm", "bc"))
        terms["nmse"] = float(err)
        pen = self.parsimony * cx + self.weights.get("constants", 0.0) * terms["constants"]
        terms["parsimony_penalty"] = pen
        sb = ScoreBreakdown(err + pen, terms=terms, resources={
            "evaluations": 1, "simulator_calls": int(sims is not None and self.mode != "tabular"),
            "seconds": round(time.perf_counter() - t0, 5)})
        self._cache[key] = sb
        return sb

    def _bad(self, status, reason, cx, t0, key):
        sb = ScoreBreakdown(float("inf"), status, {"complexity": cx}, [status],
                            {"evaluations": 1, "seconds": time.perf_counter() - t0}, reason)
        self._cache[key] = sb
        return sb


def latent_geometry(graph, X: np.ndarray, encoder, labels: np.ndarray, *, k: int = 5,
                    max_points: int = 600, seed: int = 0) -> dict:
    """Latent-geometry diagnostics: neighbourhood compactness (mean distance to the k nearest
    neighbours, in standardised coordinates) and silhouette score with ``labels``, for
    the raw feature space and the frozen encoder's latent space."""
    from scipy.spatial import cKDTree

    def standard(a):
        return (a - a.mean(0)) / np.where(a.std(0) > 0, a.std(0), 1.0)

    rng = np.random.default_rng(seed)
    idx = np.arange(len(X)) if len(X) <= max_points else np.sort(
        rng.choice(len(X), max_points, replace=False))
    out = {}
    for name, space in (("raw", standard(np.asarray(X, float))),
                        ("latent", standard(encoder.encode(graph, X)))):
        P, lab = space[idx], np.asarray(labels)[idx]
        d, _ = cKDTree(P).query(P, k=min(k + 1, len(P)))
        comp = float(np.mean(d[:, 1:]))
        D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
        uniq = np.unique(lab)
        sil = None
        if 1 < len(uniq) < len(P):
            a = np.array([D[i, lab == lab[i]].sum() / max((lab == lab[i]).sum() - 1, 1)
                          for i in range(len(P))])
            b = np.array([min(D[i, lab == u].mean() for u in uniq if u != lab[i])
                          for i in range(len(P))])
            sil = float(np.mean((b - a) / np.maximum(np.maximum(a, b), 1e-12)))
        out[name] = {"compactness": comp, "silhouette": sil}
    return out
