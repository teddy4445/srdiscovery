"""gplearn adapter (optional extra ``gplearn``).

Operator semantics are preserved exactly: gplearn's protected functions use a
0.001 threshold, so they are exported to the dedicated operator IDs
``gp_div``, ``gp_log`` and ``gp_inv`` (never to ``pdiv``/``plog``/``pinv``,
whose threshold is 1e-10). ``sqrt`` (gplearn: ``sqrt(|x|)``) maps to ``psqrt``.

Coupling: ``native_fit``. gplearn's custom fitness (``make_fitness``) is a
pointwise function of ``(y, y_pred, w)`` and cannot score an expression tree,
so an expression-level objective is either rejected or, with
``rerank=True``, applied only to the final candidate pool and recorded as
coupling mode ``rerank``.
"""

from __future__ import annotations

import time

import numpy as np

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

#: our operator ID -> gplearn function name
GRAMMAR_TO_GPLEARN = {
    "add": "add", "sub": "sub", "mul": "mul",
    "gp_div": "div", "pdiv": "div", "div": "div",
    "gp_log": "log", "plog": "log", "log": "log",
    "psqrt": "sqrt", "sqrt": "sqrt",
    "gp_inv": "inv", "pinv": "inv",
    "neg": "neg", "abs": "abs", "max": "max", "min": "min",
    "sin": "sin", "cos": "cos", "tan": "tan",
    "pexp": "pexp",
}

#: gplearn has no exponential; ``pexp`` is registered as a custom function with this
#: library's exact semantics (``exp(clip(x, -50, 50))``), so export stays exact.
CUSTOM_FUNCTIONS = ("pexp",)


def _gplearn_pexp(x):
    from ...expressions.operators import _pexp

    return _pexp(x)


def _custom(name):
    from gplearn.functions import make_function

    return make_function(function=_gplearn_pexp, name="pexp", arity=1, wrap=False)
#: gplearn function name -> exported operator ID (exact semantics)
GPLEARN_TO_OP = {
    "add": "add", "sub": "sub", "mul": "mul", "div": "gp_div", "log": "gp_log",
    "sqrt": "psqrt", "inv": "gp_inv", "neg": "neg", "abs": "abs", "max": "max",
    "min": "min", "sin": "sin", "cos": "cos", "tan": "tan", "pexp": "pexp",
}


def program_to_expr(program: list, feature_names: list[str]) -> Expr:
    """Convert a gplearn prefix program (list of functions / ints / floats)."""
    pos = 0

    def rec() -> Expr:
        nonlocal pos
        node = program[pos]
        pos += 1
        if isinstance(node, int | np.integer):
            return Var(feature_names[int(node)])
        if isinstance(node, float | np.floating):
            return Const(float(node))
        name = getattr(node, "name", None)
        if name not in GPLEARN_TO_OP:
            raise ValueError(f"gplearn function {name!r} has no exact operator mapping")
        args = tuple(rec() for _ in range(node.arity))
        return Call(GPLEARN_TO_OP[name], args)

    expr = rec()
    if pos != len(program):
        raise ValueError("malformed gplearn program")
    return expr


class GplearnAdapter:
    engine_id = "gplearn"

    def __init__(self, parsimony_coefficient: float = 0.001, tournament_size: int = 20,
                 p_crossover: float = 0.9, p_subtree_mutation: float = 0.01,
                 p_hoist_mutation: float = 0.01, p_point_mutation: float = 0.01,
                 const_range: tuple[float, float] = (-2.0, 2.0), init_depth=(2, 6),
                 rerank: bool = False, n_final: int = 40, parsimony: float = 1e-3) -> None:
        self.kw = dict(parsimony_coefficient=parsimony_coefficient, tournament_size=tournament_size,
                       p_crossover=p_crossover, p_subtree_mutation=p_subtree_mutation,
                       p_hoist_mutation=p_hoist_mutation, p_point_mutation=p_point_mutation,
                       const_range=tuple(const_range), init_depth=tuple(init_depth))
        self.rerank = rerank
        self.n_final = n_final
        self.parsimony = parsimony

    @staticmethod
    def check_available() -> None:
        import gplearn  # noqa: F401

    def capabilities(self) -> BackendCapabilities:
        from importlib.metadata import version

        try:
            v = version("gplearn")
        except Exception:
            v = "unavailable"
        return BackendCapabilities(
            engine_id=self.engine_id, version=v, equation_forms=REDUCIBLE_FORMS,
            primitives=tuple(sorted(set(GPLEARN_TO_OP.values()))),
            constraints=("init_depth", "parsimony_coefficient"), seed_control=True,
            budget_types=("max_generations",), candidate_callback=False,
            coupling_modes=("native_fit", "rerank"), export_support=("json", "python", "sympy"),
            optional_dependency="gplearn")

    def function_set(self, grammar_ops: list[str]) -> list[str]:
        out, bad = [], []
        for op in grammar_ops:
            g = GRAMMAR_TO_GPLEARN.get(op)
            (bad.append(op) if g is None else out.append(g))
        if bad:
            raise ValueError(f"gplearn cannot represent operators {bad}; supported: "
                             f"{sorted(GRAMMAR_TO_GPLEARN)}")
        return [_custom(g) if g in CUSTOM_FUNCTIONS else g for g in dict.fromkeys(out)]

    def search(self, problem: SearchProblem, budget: SearchBudget | None = None, *, seed: int = 0,
               evaluator: CandidateEvaluator | None = None) -> CandidateSet:
        from gplearn.genetic import SymbolicRegressor

        budget = budget or SearchBudget()
        custom = evaluator is not None and not isinstance(evaluator, ErrorComplexityObjective)
        if custom and not self.rerank:
            raise ValueError("gplearn supports only native_fit coupling (pointwise fitness); pass "
                             "rerank=True to apply the objective to the final pool as a rerank arm")
        t0 = time.perf_counter()
        names = list(problem.variables)
        X = np.column_stack([problem.train[v] for v in names])
        y = np.asarray(problem.y_train, float)
        ops = [o for o, w in problem.grammar.operators.items() if w > 0]
        est = SymbolicRegressor(
            population_size=budget.population_size,
            generations=budget.max_generations or 20,
            function_set=self.function_set(ops),
            max_samples=1.0, random_state=int(seed) % (2**31), n_jobs=1, verbose=0, **self.kw)
        est.fit(X, y)
        ctx = ScoringContext(problem.train, y, "train", problem.grammar, problem)
        scorer = evaluator if custom else ErrorComplexityObjective(parsimony=self.parsimony)
        progs = [est._program] + sorted(
            (p for p in est._programs[-1] if p is not None), key=lambda p: p.raw_fitness_)
        cands: dict[str, Candidate] = {}
        parity = []
        for prog in progs:
            expr = program_to_expr(prog.program, names)
            native = prog.execute(X)
            exported = evaluate(expr, problem.train)
            ok = np.isfinite(native) & np.isfinite(exported)
            parity.append(float(np.max(np.abs(native[ok] - exported[ok]))) if ok.any() else 0.0)
            if expr.key() in cands:
                continue
            c = Candidate(expr, scorer.score(expr, ctx), expr.complexity(problem.grammar),
                          raw=str(prog), origin="gplearn")
            cands[c.key] = c
            if len(cands) >= self.n_final:
                break
        ordered = sorted(cands.values(), key=lambda c: (c.train.total, c.complexity, c.key))
        return CandidateSet(
            candidates=[c for c in ordered if c.train.valid] or ordered, engine=self.engine_id,
            termination_reason="max_generations", budget=budget,
            budget_used={"generations": len(est.run_details_["generation"]),
                         "evaluations": int(budget.population_size
                                            * len(est.run_details_["generation"])),
                         "seconds": round(time.perf_counter() - t0, 4)},
            coupling_mode="rerank" if custom else "native_fit",
            trace=[{"export_parity_max_abs": parity,
                    "operator_mapping": {o: GRAMMAR_TO_GPLEARN[o] for o in ops},
                    "best_raw_fitness": [float(v) for v in est.run_details_["best_fitness"]]}],
        )
