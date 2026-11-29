"""Equation learner (EQL; Martius & Lampert 2016, Sahoo et al. 2018), native CPU engine.

A feed-forward network whose hidden units are symbolic primitives: each layer computes
``z = W h + b`` and applies identity, ``sin``, ``cos`` (if the grammar allows them) and
pairwise products (if ``mul`` is allowed) to slices of ``z``; the output is linear.
Training follows the three-phase schedule of Sahoo et al.: no regularisation (first
quarter), L1 on all weights (until ``l1_end`` of the steps), then weights with
``|w| < threshold`` are fixed to zero and the rest are refitted without regularisation.
Inputs are standardised on the training rows and the scaling is folded back into the
exported expression, which is checked against the network's own prediction.

Every restart (seed, L1 strength) yields one candidate. Coupling: ``native_fit``; a
custom objective may rescore the restart set (``rerank=True``, coupling ``rerank``) but
cannot steer the gradient training.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ... import nn, progress
from ...expressions.ast import Call, Const, Expr, Var
from ...expressions.evaluate import evaluate
from ..objectives import ErrorComplexityObjective
from ..protocol import (
    REDUCIBLE_FORMS,
    BackendCapabilities,
    Candidate,
    CandidateEvaluator,
    CandidateSet,
    ScoringContext,
    SearchBudget,
    SearchProblem,
)


@dataclass
class EQLConfig:
    layers: int = 2
    n_identity: int = 2
    n_sin: int = 1
    n_cos: int = 1
    n_mul: int = 2
    steps: int = 2000
    lr: float = 0.01
    l1: tuple = (1e-3, 3e-3, 1e-2)
    restarts: int = 1
    threshold: float = 0.05
    l1_start: float = 0.25
    l1_end: float = 0.7
    parsimony: float = 1e-3
    rerank: bool = False
    zero_tol: float = 1e-10
    simplify: bool = True
    extra: dict = field(default_factory=dict)


def _lin(terms: list[tuple[float, Expr]], bias: float, tol: float) -> Expr:
    out: Expr | None = None
    for w, e in terms:
        if abs(w) <= tol:
            continue
        t = e if w == 1.0 else Call("mul", (Const(float(w)), e))
        out = t if out is None else Call("add", (out, t))
    if abs(bias) > tol or out is None:
        b = Const(float(bias))
        out = b if out is None else Call("add", (out, b))
    return out


class _Poly:
    """Polynomial over atoms (variables, sin/cos of simplified inner polynomials), used to
    flatten the network's nested affine maps into a compact sum of monomials."""

    def __init__(self, terms=None, atoms=None):
        self.terms = dict(terms or {})   # tuple(sorted atom keys) -> coefficient
        self.atoms = dict(atoms or {})   # atom key -> Expr

    @classmethod
    def const(cls, c):
        return cls({(): float(c)})

    @classmethod
    def atom(cls, e: Expr):
        return cls({(e.key(),): 1.0}, {e.key(): e})

    def __add__(self, o):
        t = dict(self.terms)
        for k, v in o.terms.items():
            t[k] = t.get(k, 0.0) + v
        return _Poly(t, {**self.atoms, **o.atoms})

    def scale(self, c):
        return _Poly({k: v * c for k, v in self.terms.items()}, self.atoms)

    def __mul__(self, o):
        t = {}
        for k1, v1 in self.terms.items():
            for k2, v2 in o.terms.items():
                k = tuple(sorted(k1 + k2))
                t[k] = t.get(k, 0.0) + v1 * v2
        return _Poly(t, {**self.atoms, **o.atoms})

    def prune(self, rel=1e-9):
        big = max([abs(v) for v in self.terms.values()] + [0.0])
        return _Poly({k: v for k, v in self.terms.items() if abs(v) > rel * big}, self.atoms)

    def to_expr(self) -> Expr:
        out = None
        for k in sorted(self.terms, key=lambda k: (len(k), k)):
            c = self.terms[k]
            mono = None
            for a in k:
                mono = self.atoms[a] if mono is None else Call("mul", (mono, self.atoms[a]))
            t = Const(c) if mono is None else (mono if c == 1.0 else
                                                Call("mul", (Const(c), mono)))
            out = t if out is None else Call("add", (out, t))
        return out if out is not None else Const(0.0)


def simplify_affine(e: Expr, rel: float = 1e-9) -> Expr:
    """Expand sums/products/scalings into monomials over variables and sin/cos atoms."""
    def rec(x) -> _Poly:
        if isinstance(x, Const):
            return _Poly.const(x.value)
        if isinstance(x, Var):
            return _Poly.atom(x)
        a = [rec(y) for y in x.args]
        if x.op == "add":
            return a[0] + a[1]
        if x.op == "sub":
            return a[0] + a[1].scale(-1.0)
        if x.op == "mul":
            return a[0] * a[1]
        if x.op == "div" and set(a[1].terms) == {()}:
            return a[0].scale(1.0 / a[1].terms[()])
        if x.op in ("sin", "cos"):
            inner = a[0].prune(rel)
            if set(inner.terms) <= {()}:
                v = inner.terms.get((), 0.0)
                return _Poly.const(float(np.sin(v) if x.op == "sin" else np.cos(v)))
            return _Poly.atom(Call(x.op, (inner.to_expr(),)))
        return _Poly.atom(Call(x.op, tuple(y.to_expr() for y in a)))

    return rec(e).prune(rel).to_expr()


def _is_zero(e: Expr) -> bool:
    return isinstance(e, Const) and e.value == 0.0


class EQLSearch:
    engine_id = "eql"

    def __init__(self, config: EQLConfig | dict | None = None, **overrides) -> None:
        d = {} if config is None else (config if isinstance(config, dict) else config.__dict__)
        d = {**d, **overrides}
        if "l1" in d:
            d["l1"] = tuple(d["l1"])
        self.config = EQLConfig(**d)

    def capabilities(self) -> BackendCapabilities:
        from ..._version import __version__

        return BackendCapabilities(
            engine_id=self.engine_id, version=__version__, equation_forms=REDUCIBLE_FORMS,
            primitives=("add", "mul", "sin", "cos"), constraints=("layers", "units"),
            seed_control=True, budget_types=("max_seconds",), candidate_callback=False,
            coupling_modes=("native_fit", "rerank"), export_support=("json", "latex", "python"))

    # ------------------------------------------------------------------ network
    def _units(self, grammar) -> dict:
        ops = set(grammar.operators) if grammar is not None else {"mul", "sin", "cos"}
        c = self.config
        return {"id": c.n_identity, "sin": c.n_sin if "sin" in ops else 0,
                "cos": c.n_cos if "cos" in ops else 0, "mul": c.n_mul if "mul" in ops else 0}

    @staticmethod
    def _width_in(u):
        return u["id"] + u["sin"] + u["cos"] + 2 * u["mul"]

    @staticmethod
    def _width_out(u):
        return u["id"] + u["sin"] + u["cos"] + u["mul"]

    def _init(self, rng, n_in, u):
        p, width = {}, n_in
        for li in range(self.config.layers):
            p[f"W{li}"] = rng.normal(0, 1 / np.sqrt(width), (width, self._width_in(u)))
            p[f"b{li}"] = np.zeros(self._width_in(u))
            width = self._width_out(u)
        p["Wo"] = rng.normal(0, 1 / np.sqrt(width), (width, 1))
        p["bo"] = np.zeros(1)
        return p

    def _forward(self, p, X, u, masks=None):
        import autograd.numpy as anp

        h = X
        for li in range(self.config.layers):
            W = p[f"W{li}"] * (masks[f"W{li}"] if masks else 1.0)
            z = anp.dot(h, W) + p[f"b{li}"]
            k = 0
            parts = []
            for kind in ("id", "sin", "cos"):
                n = u[kind]
                if n:
                    seg = z[:, k:k + n]
                    parts.append(seg if kind == "id" else (anp.sin(seg) if kind == "sin"
                                                           else anp.cos(seg)))
                k += n
            if u["mul"]:
                a, b = z[:, k:k + u["mul"]], z[:, k + u["mul"]:k + 2 * u["mul"]]
                parts.append(a * b)
            h = anp.concatenate(parts, axis=1)
        Wo = p["Wo"] * (masks["Wo"] if masks else 1.0)
        return (anp.dot(h, Wo) + p["bo"])[:, 0]

    # ------------------------------------------------------------------ export
    def _export(self, p, masks, u, variables, mu, sd, ymu, ysd) -> Expr:
        tol = self.config.zero_tol
        h = [Call("div", (Call("sub", (Var(v), Const(float(m)))), Const(float(s))))
             if (m != 0.0 or s != 1.0) else Var(v) for v, m, s in zip(variables, mu, sd)]
        for li in range(self.config.layers):
            W = p[f"W{li}"] * masks[f"W{li}"]
            b = p[f"b{li}"]
            z = []
            for j in range(W.shape[1]):
                terms = [(W[i, j], h[i]) for i in range(len(h)) if not _is_zero(h[i])]
                z.append(_lin(terms, b[j], tol))
            out, k = [], 0
            for kind in ("id", "sin", "cos"):
                for j in range(u[kind]):
                    e = z[k + j]
                    out.append(e if kind == "id" else Call(kind, (e,)))
                k += u[kind]
            for j in range(u["mul"]):
                a, c = z[k + j], z[k + u["mul"] + j]
                out.append(Const(0.0) if _is_zero(a) or _is_zero(c) else Call("mul", (a, c)))
            h = out
        Wo = (p["Wo"] * masks["Wo"])[:, 0]
        expr = _lin([(Wo[i], h[i]) for i in range(len(h)) if not _is_zero(h[i])],
                    float(p["bo"][0]), tol)
        if ysd != 1.0 or ymu != 0.0:
            expr = _lin([(ysd, expr)], ymu, tol)
        return simplify_affine(expr) if self.config.simplify else expr

    # ------------------------------------------------------------------ search
    def search(self, problem: SearchProblem, budget: SearchBudget | None = None, *, seed: int = 0,
               evaluator: CandidateEvaluator | None = None) -> CandidateSet:
        custom = evaluator is not None and not isinstance(evaluator, ErrorComplexityObjective)
        if custom and not self.config.rerank:
            raise ValueError("EQL supports native_fit coupling; set rerank=True to rescore its "
                             "restarts with a custom objective")
        t0 = time.perf_counter()
        c = self.config
        variables = list(problem.variables)
        X = np.column_stack([np.asarray(problem.train[v], float) for v in variables])
        y = np.asarray(problem.y_train, float)
        mu, sd = X.mean(0), np.where(X.std(0) > 0, X.std(0), 1.0)
        ymu, ysd = float(y.mean()), float(y.std()) or 1.0
        Xs, ys = (X - mu) / sd, (y - ymu) / ysd
        u = self._units(problem.grammar)
        ev = evaluator if custom else ErrorComplexityObjective(parsimony=c.parsimony)
        ctx = ScoringContext(problem.train, problem.y_train, "train", problem.grammar, problem)
        cands, trace = {}, []
        n1, n2 = int(c.l1_start * c.steps), int(c.l1_end * c.steps)
        deadline = (t0 + budget.max_seconds) if budget and budget.max_seconds else None
        for r in range(c.restarts):
            for lam in c.l1:
                if deadline and time.perf_counter() > deadline:
                    break
                rng = np.random.default_rng([seed, r, int(lam * 1e6)])
                p = self._init(rng, X.shape[1], u)
                keys = [k for k in p if k.startswith("W")]

                def mse(q, masks=None):
                    import autograd.numpy as anp

                    return anp.mean((self._forward(q, Xs, u, masks) - ys) ** 2)

                def reg(q, lam=lam, keys=keys):
                    import autograd.numpy as anp

                    return mse(q) + lam * sum(anp.sum(anp.abs(q[k])) for k in keys)

                p, _ = nn.adam(mse, p, steps=n1, lr=c.lr)
                p, _ = nn.adam(reg, p, steps=n2 - n1, lr=c.lr)
                masks = {k: (np.abs(p[k]) >= c.threshold).astype(float) for k in keys}
                p, hist = nn.adam(lambda q, m=masks: mse(q, m), p, steps=c.steps - n2, lr=c.lr)
                expr = self._export(p, masks, u, variables, mu, sd, ymu, ysd)
                with np.errstate(all="ignore"):
                    ours = np.asarray(evaluate(expr, problem.train), float) * np.ones(len(y))
                net = np.asarray(self._forward(p, Xs, u, masks)) * ysd + ymu
                parity = float(np.max(np.abs(ours - net))) if len(y) else 0.0
                active = int(sum(m.sum() for m in masks.values()))
                trace.append({"restart": r, "l1": lam, "final_mse": float(hist[-1]) if hist
                              else None, "active_weights": active, "export_parity": parity})
                progress.emit("search", engine=self.engine_id, target=problem.target,
                              step=len(trace) - 1, best=trace[-1]["final_mse"],
                              active_weights=active)
                if not np.all(np.isfinite(ours)):
                    continue
                cand = Candidate(expr, ev.score(expr, ctx), expr.complexity(problem.grammar),
                                 raw=f"EQL(restart={r}, l1={lam}, active={active})",
                                 origin="eql")
                cands.setdefault(cand.key, cand)
        ordered = sorted(cands.values(), key=lambda x: (x.train.total, x.complexity, x.key))
        return CandidateSet(
            candidates=ordered, engine=self.engine_id, termination_reason="restarts_complete",
            budget=budget or SearchBudget(max_generations=None),
            budget_used={"evaluations": len(trace),
                         "seconds": round(time.perf_counter() - t0, 3)},
            coupling_mode="rerank" if custom else "native_fit", trace=trace)
