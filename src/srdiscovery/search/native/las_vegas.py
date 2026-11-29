"""Las Vegas full-binary-tree search (after SciMED, Keren et al. 2023).

Randomly samples full binary trees (every internal node is a binary
operator) with ``2..max_leaves`` leaves, fits coefficients (linear scaling
plus least-squares refinement of leaf constants) and keeps a Pareto archive.

Knowledge insertion points:

* ``sampling_policy``: ``{"feature": "h3", "fraction": 0.8}`` – that fraction
  of sampled trees must contain the feature;
* ``must_include``: hard structural constraint (all candidates contain these
  features), enforced at sampling time;
* adaptive candidate sampling: leaf-sampling weights move toward variables
  that appear in the best candidates of each batch (rate ``adapt_rate``).

``enumeration="exhaustive"`` enumerates full binary trees of exact node counts (a brute search
(``algo/equation_brute_search.py``): every full binary tree with exactly ``n`` nodes for
``n`` in ``size_range`` (binary operators inside, input variables at the leaves, no
constant leaves), each calibrated as ``a * f + b``. When the space is larger than
``n_samples``, trees are drawn uniformly from it instead (recorded as ``capped``).
"""


from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import cache
from itertools import product

import numpy as np

from ..._version import __version__
from ...expressions.ast import Call, Const, Expr, Var
from ...expressions.evaluate import evaluate
from ..objectives import ErrorComplexityObjective, fit_affine, refine_constants
from ..protocol import (
    REDUCIBLE_FORMS,
    BackendCapabilities,
    Candidate,
    CandidateEvaluator,
    CandidateSet,
    ScoreBreakdown,
    ScoringContext,
    SearchBudget,
    SearchProblem,
)
from ..selection import ParetoArchive

BINARY = ("add", "sub", "mul", "div", "pdiv", "gp_div", "max", "min")


@cache
def _topologies(n_leaves: int) -> tuple:
    """All full binary tree shapes with ``n_leaves`` leaves (nested tuples; None = leaf)."""
    if n_leaves == 1:
        return (None,)
    out = []
    for k in range(1, n_leaves):
        for left in _topologies(k):
            for right in _topologies(n_leaves - k):
                out.append((left, right))
    return tuple(out)


def _n_internal(shape) -> int:
    return 0 if shape is None else 1 + _n_internal(shape[0]) + _n_internal(shape[1])


def _build(shape, ops, leaves, oi=0, li=0):
    if shape is None:
        return Var(leaves[li]), oi, li + 1
    left, oi2, li2 = _build(shape[0], ops, leaves, oi + 1, li)
    right, oi3, li3 = _build(shape[1], ops, leaves, oi2, li2)
    return Call(ops[oi], (left, right)), oi3, li3


def tree_space_size(n_nodes: int, n_ops: int, n_vars: int) -> int:
    if n_nodes % 2 == 0:
        return 0
    k = (n_nodes - 1) // 2
    return len(_topologies(k + 1)) * n_ops ** k * n_vars ** (k + 1)


def iter_trees(n_nodes: int, ops: list[str], variables: list[str]):
    """Every full binary tree with ``n_nodes`` nodes (odd)."""
    if n_nodes % 2 == 0:
        return
    k = (n_nodes - 1) // 2
    for shape in _topologies(k + 1):
        for op_seq in product(ops, repeat=k):
            for leaf_seq in product(variables, repeat=k + 1):
                yield _build(shape, op_seq, leaf_seq)[0]


def sample_tree(rng, n_nodes: int, ops: list[str], variables: list[str], required=()):
    k = (n_nodes - 1) // 2
    shapes = _topologies(k + 1)
    shape = shapes[int(rng.integers(len(shapes)))]
    op_seq = [ops[int(rng.integers(len(ops)))] for _ in range(k)]
    leaf_seq = [variables[int(rng.integers(len(variables)))] for _ in range(k + 1)]
    for i, f in enumerate(list(required)[: k + 1]):
        leaf_seq[i] = f
    leaf_seq = [leaf_seq[i] for i in rng.permutation(k + 1)]
    return _build(shape, op_seq, leaf_seq)[0]


@dataclass
class LasVegasTreeSearch:
    engine_id: str = "las_vegas"
    max_leaves: int = 4
    n_samples: int | None = None
    constant_leaf_probability: float = 0.15
    sampling_policy: dict | None = None
    must_include: tuple[str, ...] = ()
    adapt_rate: float = 0.3
    batch: int = 100
    refine: bool = True
    parsimony: float = 1e-3
    stop_nmse: float | None = 1e-14
    enumeration: str = "random"
    size_range: tuple[int, ...] = (5,)
    weights_history: list = field(default_factory=list, repr=False)

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            engine_id=self.engine_id, version=__version__, equation_forms=REDUCIBLE_FORMS,
            primitives=BINARY, constraints=("max_leaves", "must_include", "sampling_policy"),
            seed_control=True, budget_types=("max_evaluations", "max_seconds"),
            candidate_callback=True, coupling_modes=("native_fit", "in_search"),
            export_support=("json", "latex", "python", "sympy"))

    def _tree(self, rng, leaves: list[Expr], ops: list[str]) -> Expr:
        if len(leaves) == 1:
            return leaves[0]
        k = int(rng.integers(1, len(leaves)))
        op = ops[int(rng.integers(len(ops)))]
        return Call(op, (self._tree(rng, leaves[:k], ops), self._tree(rng, leaves[k:], ops)))

    def _exhaustive(self, problem, budget, seed, evaluator) -> CandidateSet:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        g = problem.grammar
        ops = [o for o, w in g.operators.items() if w > 0 and o in BINARY]
        variables = list(problem.variables)
        custom = evaluator is not None and not isinstance(evaluator, ErrorComplexityObjective)
        scorer = evaluator if custom else ErrorComplexityObjective(parsimony=self.parsimony)
        ctx = ScoringContext(problem.train, np.asarray(problem.y_train, float), "train", g, problem)
        cap = self.n_samples or budget.max_evaluations
        sizes = {n: tree_space_size(n, len(ops), len(variables)) for n in self.size_range}
        archive = ParetoArchive(error_term=None)
        seen: dict[str, Candidate] = {}
        invalid: dict[str, int] = {}
        n_eval, capped = 0, {}
        pol = self.sampling_policy or {}
        for n_nodes in self.size_range:
            space = sizes[n_nodes]
            if cap is not None and space > cap:
                capped[n_nodes] = space
                per = max(1, cap // len(self.size_range))
                trees = (sample_tree(rng, n_nodes, ops, variables,
                                     list(self.must_include) + ([pol["feature"]] if pol and
                                                                rng.random() < pol.get(
                                                                    "fraction", 0) else []))
                         for _ in range(per))
            else:
                trees = iter_trees(n_nodes, ops, variables)
            for tree in trees:
                if self.must_include and not set(self.must_include) <= tree.variables():
                    continue
                key = tree.key()
                if key in seen:
                    continue
                n_eval += 1
                with np.errstate(all="ignore"):
                    f = evaluate(tree, problem.train)
                if not np.all(np.isfinite(f)):
                    invalid["invalid_nonfinite"] = invalid.get("invalid_nonfinite", 0) + 1
                    seen[key] = None
                    continue
                fitted = fit_affine(tree, f, ctx.y)[0]
                sb = scorer.score(fitted, ctx)
                c = Candidate(fitted, sb, fitted.complexity(g), raw=str(tree), origin="las_vegas")
                seen[key] = c
                if sb.valid:
                    archive.add(c)
                else:
                    invalid[sb.status] = invalid.get(sb.status, 0) + 1
        valid = sorted((c for c in seen.values() if c is not None and c.train.valid),
                       key=lambda c: (c.train.total, c.complexity, c.key))
        pool = {c.key: c for c in archive.members()}
        for c in valid[:30]:
            pool.setdefault(c.key, c)
        cands = sorted(pool.values(), key=lambda c: (c.train.total, c.complexity, c.key))
        return CandidateSet(
            candidates=cands, engine=self.engine_id,
            termination_reason="space_capped" if capped else "space_exhausted", budget=budget,
            budget_used={"evaluations": n_eval, "seconds": round(time.perf_counter() - t0, 4)},
            coupling_mode="in_search" if custom else "native_fit",
            trace=[{"enumeration": "exhaustive", "size_range": list(self.size_range),
                    "space_sizes": sizes, "capped": capped}], invalid_counts=invalid)

    def search(self, problem: SearchProblem, budget: SearchBudget | None = None, *, seed: int = 0,
               evaluator: CandidateEvaluator | None = None) -> CandidateSet:
        budget = budget or SearchBudget()
        if self.enumeration == "exhaustive":
            return self._exhaustive(problem, budget, seed, evaluator)
        if self.enumeration != "random":
            raise ValueError("enumeration must be 'random' or 'exhaustive'")
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        g = problem.grammar
        ops = [o for o, w in g.operators.items() if w > 0 and o in BINARY]
        if not ops:
            raise ValueError(f"Las Vegas search needs binary operators from {BINARY}")
        variables = list(problem.variables)
        for f in self.must_include:
            if f not in variables:
                raise ValueError(f"must_include feature {f!r} not among {variables}")
        pol = self.sampling_policy or {}
        if pol and pol.get("feature") not in variables:
            raise ValueError(f"sampling_policy feature {pol.get('feature')!r} not available")
        w = np.array([float(g.terminal_weights.get(v, 1.0)) for v in variables])
        w = w / w.sum()
        custom = evaluator is not None and not isinstance(evaluator, ErrorComplexityObjective)
        scorer = evaluator if custom else ErrorComplexityObjective(parsimony=self.parsimony)
        ctx = ScoringContext(problem.train, np.asarray(problem.y_train, float), "train", g, problem)
        n_total = self.n_samples or budget.max_evaluations or (
            (budget.max_generations or 20) * budget.population_size)
        archive = ParetoArchive(error_term=None)
        seen: dict[str, Candidate] = {}
        invalid: dict[str, int] = {}
        reason, n = "max_evaluations", 0
        batch_scores: list[tuple[float, Expr]] = []
        n_policy = 0
        while n < n_total:
            if budget.max_seconds is not None and time.perf_counter() - t0 > budget.max_seconds:
                reason = "max_seconds"
                break
            L = int(rng.integers(2, self.max_leaves + 1))
            required = list(self.must_include)
            if pol and rng.random() < float(pol.get("fraction", 0.0)):
                required.append(pol["feature"])
                n_policy += 1
            required = list(dict.fromkeys(required))[:L]
            leaves: list[Expr] = [Var(v) for v in required]
            while len(leaves) < L:
                if rng.random() < self.constant_leaf_probability:
                    leaves.append(Const(1.0))
                else:
                    leaves.append(Var(variables[int(rng.choice(len(variables), p=w))]))
            leaves = [leaves[i] for i in rng.permutation(len(leaves))]
            tree = self._tree(rng, leaves, ops)
            n += 1
            key = tree.key()
            if key in seen:
                continue
            f = evaluate(tree, problem.train)
            if not np.all(np.isfinite(f)):
                sb = ScoreBreakdown(float("inf"), "invalid_nonfinite", {}, ["invalid_nonfinite"])
                invalid["invalid_nonfinite"] = invalid.get("invalid_nonfinite", 0) + 1
                seen[key] = Candidate(tree, sb, tree.complexity(g), raw=str(tree), origin="las_vegas")
                continue
            fitted = fit_affine(tree, f, ctx.y)[0]
            if self.refine and fitted.constants():
                fitted = refine_constants(fitted, problem.train, ctx.y, max_nfev=50)
            sb = scorer.score(fitted, ctx)
            c = Candidate(fitted, sb, fitted.complexity(g), raw=str(tree), origin="las_vegas")
            seen[key] = c
            if sb.valid:
                archive.add(c)
                batch_scores.append((sb.total, tree))
                if self.stop_nmse is not None and sb.terms.get("nmse", np.inf) <= self.stop_nmse:
                    reason = "target_reached"
                    break
            else:
                invalid[sb.status] = invalid.get(sb.status, 0) + 1
            if len(batch_scores) >= self.batch and self.adapt_rate > 0:
                batch_scores.sort(key=lambda t: t[0])
                top = batch_scores[: max(1, len(batch_scores) // 10)]
                freq = np.array([sum(v in e.variables() for _, e in top) for v in variables], float)
                if freq.sum() > 0:
                    w = (1 - self.adapt_rate) * w + self.adapt_rate * freq / freq.sum()
                    w = np.maximum(w, 1e-3)
                    w = w / w.sum()
                self.weights_history.append(dict(zip(variables, np.round(w, 4).tolist())))
                batch_scores = []
        valid = sorted((c for c in seen.values() if c.train.valid),
                       key=lambda c: (c.train.total, c.complexity, c.key))
        pool = {c.key: c for c in archive.members()}
        for c in valid[:30]:
            pool.setdefault(c.key, c)
        cands = sorted(pool.values(), key=lambda c: (c.train.total, c.complexity, c.key))
        return CandidateSet(
            candidates=cands, engine=self.engine_id, termination_reason=reason, budget=budget,
            budget_used={"evaluations": n, "seconds": round(time.perf_counter() - t0, 4),
                         "policy_samples": n_policy},
            coupling_mode="in_search" if custom else "native_fit",
            trace=[{"leaf_weights": self.weights_history[-5:],
                    "final_leaf_weights": dict(zip(variables, np.round(w, 4).tolist()))}],
            invalid_counts=invalid)
