"""DEAP genetic programming adapter (optional extra ``deap``).

Primitives are this package's registered operators (same NumPy functions),
so DEAP individuals and exported expressions evaluate identically. The DEAP
fitness function converts each individual to an ``Expr`` and calls the
candidate evaluator, so an expression-level objective (e.g. an LLM penalty)
is applied *inside* the search: coupling mode ``in_search``.

Defaults (crossover 0.05,
mutation 0.01, tournament 3, maximum depth 8) only when a recipe sets them;
the adapter's own defaults are generic.
"""

from __future__ import annotations

import functools
import itertools
import random
import time

import numpy as np

from ...expressions.ast import Call, Const, Expr, Var
from ...expressions.operators import get_operator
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

_COUNTER = itertools.count()


def _random_constant(lo: float, hi: float) -> float:
    return round(random.uniform(lo, hi), 3)


def individual_to_expr(ind) -> Expr:
    from deap import gp

    pos = 0

    def rec() -> Expr:
        nonlocal pos
        node = ind[pos]
        pos += 1
        if isinstance(node, gp.Primitive):
            return Call(node.name, tuple(rec() for _ in range(node.arity)))
        val = node.value
        if isinstance(val, str):
            return Var(val)
        return Const(float(val))

    out = rec()
    if pos != len(ind):
        raise ValueError("malformed DEAP individual")
    return out


class DEAPAdapter:
    engine_id = "deap"

    def __init__(self, p_crossover: float = 0.7, p_mutation: float = 0.2, tournament_size: int = 3,
                 max_depth: int | None = None, init_depth: tuple[int, int] = (1, 3),
                 hall_of_fame: int = 20, parsimony: float = 1e-3) -> None:
        self.p_crossover = p_crossover
        self.p_mutation = p_mutation
        self.tournament_size = tournament_size
        self.max_depth = max_depth
        self.init_depth = tuple(init_depth)
        self.hall_of_fame = hall_of_fame
        self.parsimony = parsimony

    @staticmethod
    def check_available() -> None:
        import deap  # noqa: F401

    def capabilities(self) -> BackendCapabilities:
        from importlib.metadata import version

        try:
            v = version("deap")
        except Exception:
            v = "unavailable"
        from ...expressions.operators import operator_names

        return BackendCapabilities(
            engine_id=self.engine_id, version=v, equation_forms=REDUCIBLE_FORMS,
            primitives=tuple(operator_names()), constraints=("max_depth",), seed_control=True,
            budget_types=("max_generations", "early_stop_rel_improvement"),
            candidate_callback=True, coupling_modes=("native_fit", "in_search"),
            export_support=("json", "python", "sympy"), optional_dependency="deap")

    def search(self, problem: SearchProblem, budget: SearchBudget | None = None, *, seed: int = 0,
               evaluator: CandidateEvaluator | None = None) -> CandidateSet:
        from deap import base, creator, gp, tools

        budget = budget or SearchBudget()
        t0 = time.perf_counter()
        g = problem.grammar
        names = list(problem.variables)
        ctx = ScoringContext(problem.train, np.asarray(problem.y_train, float), "train", g, problem)
        custom = evaluator is not None and not isinstance(evaluator, ErrorComplexityObjective)
        scorer = evaluator if custom else ErrorComplexityObjective(parsimony=self.parsimony)
        state = random.getstate()
        random.seed(int(seed))
        try:
            pset = gp.PrimitiveSet(f"SRD{next(_COUNTER)}", len(names))
            pset.renameArguments(**{f"ARG{i}": n for i, n in enumerate(names)})
            for op, w in g.operators.items():
                if w > 0:
                    spec = get_operator(op)
                    pset.addPrimitive(spec.fn, spec.arity, name=op)
            if g.constant_probability > 0:
                lo, hi = g.constant_range
                pset.addEphemeralConstant(f"srd_const_{next(_COUNTER)}",
                                          functools.partial(_random_constant, lo, hi))
            if not hasattr(creator, "SRDFitnessMin"):
                creator.create("SRDFitnessMin", base.Fitness, weights=(-1.0,))
                creator.create("SRDIndividual", gp.PrimitiveTree, fitness=creator.SRDFitnessMin)
            tb = base.Toolbox()
            tb.register("expr", gp.genHalfAndHalf, pset=pset, min_=self.init_depth[0],
                        max_=self.init_depth[1])
            tb.register("individual", tools.initIterate, creator.SRDIndividual, tb.expr)
            tb.register("population", tools.initRepeat, list, tb.individual)
            tb.register("select", tools.selTournament, tournsize=self.tournament_size)
            tb.register("mate", gp.cxOnePoint)
            tb.register("expr_mut", gp.genFull, min_=0, max_=2)
            tb.register("mutate", gp.mutUniform, expr=tb.expr_mut, pset=pset)
            depth = self.max_depth or g.max_depth
            import operator as _op

            for name in ("mate", "mutate"):
                tb.decorate(name, gp.staticLimit(key=_op.attrgetter("height"), max_value=depth))

            cache: dict[str, Candidate] = {}
            invalid: dict[str, int] = {}
            n_evals = 0

            def assess(ind) -> Candidate:
                nonlocal n_evals
                expr = individual_to_expr(ind)
                k = expr.key()
                if k not in cache:
                    n_evals += 1
                    sb = scorer.score(expr, ctx)
                    if not sb.valid:
                        invalid[sb.status] = invalid.get(sb.status, 0) + 1
                    cache[k] = Candidate(expr, sb, expr.complexity(g), raw=str(ind), origin="deap")
                return cache[k]

            def fit(ind):
                c = assess(ind)
                return (c.train.total if c.train.valid else 1e300,)

            tb.register("evaluate", fit)
            pop = tb.population(n=budget.population_size)
            hof = tools.HallOfFame(self.hall_of_fame)
            for ind in pop:
                ind.fitness.values = tb.evaluate(ind)
            hof.update(pop)
            history = [min(ind.fitness.values[0] for ind in pop)]
            reason, gen = "max_generations", 0
            max_gen = budget.max_generations or 20
            while gen < max_gen:
                if budget.max_evaluations is not None and n_evals >= budget.max_evaluations:
                    reason = "max_evaluations"
                    break
                if budget.plateaued(history):
                    reason = "early_stop_plateau"
                    break
                gen += 1
                offspring = [tb.clone(i) for i in tb.select(pop, len(pop))]
                for a, b in zip(offspring[::2], offspring[1::2]):
                    if random.random() < self.p_crossover:
                        tb.mate(a, b)
                        del a.fitness.values, b.fitness.values
                for m in offspring:
                    if random.random() < self.p_mutation:
                        tb.mutate(m)
                        del m.fitness.values
                for ind in offspring:
                    if not ind.fitness.valid:
                        ind.fitness.values = tb.evaluate(ind)
                pop[:] = offspring
                hof.update(pop)
                history.append(min(history[-1], min(ind.fitness.values[0] for ind in pop)))
            pool = list(hof) + sorted(pop, key=lambda i: i.fitness.values[0])
            cands: dict[str, Candidate] = {}
            parity = []
            for ind in pool:
                c = assess(ind)
                f = gp.compile(ind, pset)
                with np.errstate(all="ignore"):
                    native = np.asarray(f(*[problem.train[n] for n in names]), dtype=float)
                native = np.broadcast_to(native, ctx.y.shape)
                from ...expressions.evaluate import evaluate

                exported = evaluate(c.expression, problem.train)
                ok = np.isfinite(native) & np.isfinite(exported)
                parity.append(float(np.max(np.abs(native[ok] - exported[ok]))) if ok.any() else 0.0)
                if c.train.valid:
                    cands.setdefault(c.key, c)
                if len(cands) >= self.hall_of_fame + 20:
                    break
        finally:
            random.setstate(state)
        ordered = sorted(cands.values(), key=lambda c: (c.train.total, c.complexity, c.key))
        return CandidateSet(
            candidates=ordered, engine=self.engine_id, termination_reason=reason, budget=budget,
            budget_used={"generations": gen, "evaluations": n_evals,
                         "seconds": round(time.perf_counter() - t0, 4)},
            coupling_mode="in_search" if custom else "native_fit",
            trace=[{"best_history": history, "export_parity_max_abs": parity}],
            invalid_counts=invalid,
        )
