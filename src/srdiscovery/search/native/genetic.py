"""Deterministic native genetic programming search.

Tree-based GP with tournament selection, subtree crossover, subtree/point/
constant/hoist mutation, structural limits from the ``Grammar``,
optional linear-scaling coefficient fitting, constant refinement, a Pareto
archive, and a pluggable candidate-level objective (``in_search`` coupling).

Determinism: every random decision draws from one ``numpy`` Generator seeded
by ``seed``; no decision iterates over hash-ordered sets. Wall-time budgets
are honoured when given but make results machine-dependent.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ... import progress
from ..._version import __version__
from ...expressions.ast import Call, Const, Expr, Var
from ...expressions.evaluate import evaluate
from ...expressions.normalize import simplify
from ...expressions.operators import Grammar, get_operator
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


@dataclass
class GPConfig:
    tournament_size: int = 5
    p_crossover: float = 0.6
    p_subtree_mutation: float = 0.15
    p_point_mutation: float = 0.1
    p_constant_mutation: float = 0.1
    p_hoist_mutation: float = 0.05
    elitism: int = 2
    parsimony: float = 1e-3
    linear_scaling: bool = True
    refine_constants: bool = True
    refine_top_k: int = 20
    stop_nmse: float | None = 1e-14
    n_final: int = 30
    init_min_depth: int = 2

    @classmethod
    def from_dict(cls, d: dict | None) -> GPConfig:
        return cls(**(d or {}))


class GeneticProgramSearch:
    """Reference native engine (``engine_id = "native_gp"``)."""

    engine_id = "native_gp"

    def __init__(self, config: GPConfig | dict | None = None, **overrides) -> None:
        if isinstance(config, dict) or config is None:
            config = GPConfig.from_dict({**(config or {}), **overrides})
        self.config = config

    def capabilities(self) -> BackendCapabilities:
        from ...expressions.operators import operator_names

        return BackendCapabilities(
            engine_id=self.engine_id,
            version=__version__,
            equation_forms=REDUCIBLE_FORMS,
            primitives=tuple(operator_names()),
            constraints=("max_depth", "max_size", "operator_weights", "terminal_weights"),
            seed_control=True,
            budget_types=("max_generations", "max_evaluations", "max_seconds"),
            candidate_callback=True,
            coupling_modes=("native_fit", "in_search"),
            export_support=("json", "latex", "python", "sympy"),
        )

    # ------------------------------------------------------------------ trees
    def _terminal(self, rng: np.random.Generator, g: Grammar, variables: list[str],
                  weights: np.ndarray) -> Expr:
        if rng.random() < g.constant_probability:
            lo, hi = g.constant_range
            return Const(float(np.round(rng.uniform(lo, hi), 3)))
        return Var(variables[int(rng.choice(len(variables), p=weights))])

    def _random_tree(self, rng, g: Grammar, variables, vweights, ops, oweights, depth: int,
                     full: bool) -> Expr:
        if depth <= 1 or (not full and rng.random() < 0.3):
            return self._terminal(rng, g, variables, vweights)
        op = ops[int(rng.choice(len(ops), p=oweights))]
        arity = get_operator(op).arity
        return Call(op, tuple(
            self._random_tree(rng, g, variables, vweights, ops, oweights, depth - 1, full)
            for _ in range(arity)
        ))

    # -------------------------------------------------------------- operators
    @staticmethod
    def _fits(tree: Expr, g: Grammar) -> bool:
        return tree.depth() <= g.max_depth and tree.size() <= g.max_size

    def _crossover(self, rng, a: Expr, b: Expr) -> Expr:
        pa, pb = a.paths(), b.paths()
        return a.replace(pa[int(rng.integers(len(pa)))], b.get(pb[int(rng.integers(len(pb)))]))

    def _subtree_mutation(self, rng, a: Expr, make) -> Expr:
        pa = a.paths()
        return a.replace(pa[int(rng.integers(len(pa)))], make(int(rng.integers(1, 4))))

    def _point_mutation(self, rng, a: Expr, g, variables, vweights, ops) -> Expr:
        pa = a.paths()
        path = pa[int(rng.integers(len(pa)))]
        node = a.get(path)
        if isinstance(node, Call):
            arity = get_operator(node.op).arity
            same = [o for o in ops if get_operator(o).arity == arity]
            return a.replace(path, Call(same[int(rng.integers(len(same)))], node.args))
        return a.replace(path, self._terminal(rng, g, variables, vweights))

    def _constant_mutation(self, rng, a: Expr) -> Expr:
        paths = [p for p in a.paths() if isinstance(a.get(p), Const)]
        if not paths:
            return a
        path = paths[int(rng.integers(len(paths)))]
        v = a.get(path).value  # type: ignore[union-attr]
        new = float(np.round(v + rng.normal(0.0, 0.1 * max(1.0, abs(v))), 4))
        return a.replace(path, Const(new))

    def _hoist(self, rng, a: Expr) -> Expr:
        pa = a.paths()
        return a.get(pa[int(rng.integers(len(pa)))])

    # ----------------------------------------------------------------- search
    def search(self, problem: SearchProblem, budget: SearchBudget | None = None, *, seed: int = 0,
               evaluator: CandidateEvaluator | None = None) -> CandidateSet:
        cfg = self.config
        budget = budget or SearchBudget()
        g = problem.grammar
        rng = np.random.default_rng(seed)
        evaluator = evaluator or ErrorComplexityObjective(parsimony=cfg.parsimony)
        coupling = "native_fit" if isinstance(evaluator, ErrorComplexityObjective) else "in_search"
        variables = list(problem.variables)
        vw = np.array([float(g.terminal_weights.get(v, 1.0)) for v in variables])
        if vw.sum() <= 0:
            raise ValueError("terminal weights sum to zero")
        vw = vw / vw.sum()
        ops = [o for o, w in g.operators.items() if w > 0]
        ow = np.array([float(g.operators[o]) for o in ops])
        ow = ow / ow.sum()
        ctx = ScoringContext(problem.train, np.asarray(problem.y_train, float), "train", g, problem)

        def make(depth: int, full: bool = False) -> Expr:
            return self._random_tree(rng, g, variables, vw, ops, ow, depth, full)

        cache: dict[str, Candidate] = {}
        invalid_counts: dict[str, int] = {}
        n_evals = 0
        t_start = time.perf_counter()

        def assess(tree: Expr, gen: int) -> Candidate:
            nonlocal n_evals
            key = tree.key()
            hit = cache.get(key)
            if hit is not None:
                return hit
            n_evals += 1
            f = evaluate(tree, problem.train)
            if not np.all(np.isfinite(f)):
                sb = ScoreBreakdown(float("inf"), "invalid_nonfinite",
                                    {"complexity": tree.complexity(g)}, ["invalid_nonfinite"],
                                    {"evaluations": 1}, "nonfinite raw evaluation on training data")
                cand = Candidate(tree, sb, tree.complexity(g), generation=gen, raw=str(tree))
            else:
                fitted = fit_affine(tree, f, ctx.y)[0] if cfg.linear_scaling else tree
                sb = evaluator.score(fitted, ctx)
                cand = Candidate(fitted, sb, fitted.complexity(g), generation=gen, raw=str(tree))
            if not cand.train.valid:
                invalid_counts[cand.train.status] = invalid_counts.get(cand.train.status, 0) + 1
            cache[key] = cand
            return cand

        def fitness(c: Candidate) -> tuple:
            return (c.train.total if c.train.valid else float("inf"), c.complexity, c.key)

        # ramped half-and-half initialisation
        pop: list[Expr] = []
        depths = list(range(max(2, cfg.init_min_depth), max(2, g.max_depth) + 1))
        i = 0
        while len(pop) < budget.population_size:
            tree = make(depths[i % len(depths)], full=bool(i % 2))
            i += 1
            pop.append(tree if self._fits(tree, g) else self._terminal(rng, g, variables, vw))

        archive = ParetoArchive(error_term=None)
        scored = [assess(t, 0) for t in pop]
        archive.update(scored)
        trace: list[dict] = []
        reason = "max_generations"
        gen = 0
        max_gen = budget.max_generations if budget.max_generations is not None else 10**9

        def record(gen: int) -> None:
            tot = np.array([s.train.total for s in scored if s.train.valid])
            trace.append({
                "generation": gen,
                "best_total": float(tot.min()) if tot.size else None,
                "median_total": float(np.median(tot)) if tot.size else None,
                "n_valid": int(tot.size),
                "evaluations": n_evals,
                "archive_size": len(archive),
            })
            row = trace[-1]
            progress.emit("search", engine=self.engine_id, target=problem.target, step=gen,
                          best=row["best_total"], median=row["median_total"],
                          n_valid=row["n_valid"], evaluations=n_evals,
                          archive_size=row["archive_size"],
                          max_steps=budget.max_generations)

        progress.emit("search_start", engine=self.engine_id, target=problem.target,
                      max_steps=budget.max_generations, population=budget.population_size)
        record(0)
        while True:
            best = min(scored, key=fitness)
            if (cfg.stop_nmse is not None and best.train.valid
                    and best.train.terms.get("nmse", np.inf) <= cfg.stop_nmse):
                reason = "target_reached"
                break
            if gen >= max_gen:
                reason = "max_generations"
                break
            if budget.max_evaluations is not None and n_evals >= budget.max_evaluations:
                reason = "max_evaluations"
                break
            if budget.max_seconds is not None and time.perf_counter() - t_start >= budget.max_seconds:
                reason = "max_seconds"
                break
            if budget.plateaued([t["best_total"] if t["best_total"] is not None else np.inf
                                 for t in trace]):
                reason = "early_stop_plateau"
                break
            gen += 1
            order = sorted(range(len(pop)), key=lambda j: fitness(scored[j]))
            new_pop = [pop[j] for j in order[: cfg.elitism]]

            def tournament(pop=pop, scored=scored) -> Expr:
                idx = rng.integers(len(pop), size=cfg.tournament_size)
                win = min(idx.tolist(), key=lambda k: fitness(scored[k]))
                return pop[win]

            probs = np.array([cfg.p_crossover, cfg.p_subtree_mutation, cfg.p_point_mutation,
                              cfg.p_constant_mutation, cfg.p_hoist_mutation])
            p_repro = max(0.0, 1.0 - probs.sum())
            probs = np.append(probs, p_repro)
            probs = probs / probs.sum()
            while len(new_pop) < budget.population_size:
                parent = tournament()
                choice = int(rng.choice(len(probs), p=probs))
                if choice == 0:
                    child = self._crossover(rng, parent, tournament())
                elif choice == 1:
                    child = self._subtree_mutation(rng, parent, make)
                elif choice == 2:
                    child = self._point_mutation(rng, parent, g, variables, vw, ops)
                elif choice == 3:
                    child = self._constant_mutation(rng, parent)
                elif choice == 4:
                    child = self._hoist(rng, parent)
                else:
                    child = parent
                new_pop.append(child if self._fits(child, g) else parent)
            pop = new_pop
            scored = [assess(t, gen) for t in pop]
            archive.update(scored)
            record(gen)

        # Final candidates: archive members plus the best distinct population members.
        final: dict[str, Candidate] = {c.key: c for c in archive.members()}
        for c in sorted(scored, key=fitness):
            if len(final) >= len(archive) + cfg.n_final:
                break
            if c.train.valid and c.key not in final:
                final[c.key] = c
        cands = sorted(final.values(), key=fitness)
        # Semantics-preserving simplification (validity is preserved; see normalize.simplify).
        simplified: dict[str, Candidate] = {}
        for c in cands:
            s_expr = simplify(c.expression)
            if s_expr.key() != c.key:
                sb = evaluator.score(s_expr, ctx)
                if sb.valid and sb.total <= c.train.total + 1e-12:
                    c = Candidate(s_expr, sb, s_expr.complexity(g), generation=c.generation,
                                  raw=c.raw, origin=c.origin + "+simplified")
            simplified.setdefault(c.key, c)
        cands = sorted(simplified.values(), key=fitness)
        if cfg.refine_constants:
            refined = []
            for k, c in enumerate(cands):
                if k < cfg.refine_top_k and c.expression.constants():
                    new_expr = refine_constants(c.expression, problem.train, ctx.y)
                    if new_expr is not c.expression:
                        sb = evaluator.score(new_expr, ctx)
                        if sb.valid and sb.total <= c.train.total:
                            c = Candidate(new_expr, sb, new_expr.complexity(g), generation=c.generation,
                                          raw=c.raw, origin="search+refined")
                refined.append(c)
            uniq: dict[str, Candidate] = {}
            for c in refined:
                uniq.setdefault(c.key, c)
            cands = sorted(uniq.values(), key=fitness)
        return CandidateSet(
            candidates=cands,
            engine=self.engine_id,
            termination_reason=reason,
            budget=budget,
            budget_used={"generations": gen, "evaluations": n_evals,
                         "seconds": round(time.perf_counter() - t_start, 4)},
            coupling_mode=coupling,
            trace=trace,
            invalid_counts=invalid_counts,
        )
