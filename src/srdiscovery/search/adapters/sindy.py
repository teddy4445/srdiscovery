"""PySINDy adapter (optional extra ``sindy``).

Coupling mode: ``native_fit`` only (SINDy fits sparse linear combinations of
library terms; it cannot call an expression-level objective). The fitted
model is exported into the native AST and the export is verified by
comparing PySINDy's own predictions with the exported expression.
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


class SINDyAdapter:
    engine_id = "sindy"

    #: Extra library functions (exp, log, sin, cos, sqrt|.|), applied to
    #: each input with the registry's protected semantics so the export is exact.
    FUNCTIONS = {"exp": "pexp", "log": "plog", "sin": "sin", "cos": "cos",
                 "sqrt_abs": "psqrt"}

    def __init__(self, degree: int = 2, thresholds: tuple[float, ...] = (0.01, 0.05, 0.1, 0.2),
                 parsimony: float = 1e-3, functions: tuple[str, ...] = ()) -> None:
        unknown = [f for f in functions if f not in self.FUNCTIONS]
        if unknown:
            raise ValueError(f"unknown SINDy library functions {unknown}; "
                             f"known: {sorted(self.FUNCTIONS)}")
        self.functions = tuple(functions)
        self.degree = int(degree)
        self.thresholds = tuple(float(t) for t in thresholds)
        self.parsimony = parsimony

    @staticmethod
    def check_available() -> None:
        import pysindy  # noqa: F401

    def capabilities(self) -> BackendCapabilities:
        try:
            from importlib.metadata import version

            v = version("pysindy")
        except Exception:
            v = "unavailable"
        return BackendCapabilities(
            engine_id=self.engine_id, version=v, equation_forms=REDUCIBLE_FORMS,
            primitives=("add", "mul"), constraints=("polynomial_library",), seed_control=False,
            budget_types=(), candidate_callback=False, coupling_modes=("native_fit",),
            export_support=("json",), optional_dependency="sindy")

    @staticmethod
    def _term_expr(powers: np.ndarray, variables: list[str]) -> Expr | None:
        expr: Expr | None = None
        for v, p in zip(variables, powers):
            for _ in range(int(p)):
                expr = Var(v) if expr is None else Call("mul", (expr, Var(v)))
        return expr

    def _export(self, coefs: np.ndarray, powers: np.ndarray, variables: list[str]) -> Expr:
        expr: Expr | None = None
        for c, pw in zip(coefs, powers):
            if c == 0:
                continue
            term = self._term_expr(pw, variables)
            t = Const(float(c)) if term is None else Call("mul", (Const(float(c)), term))
            expr = t if expr is None else Call("add", (expr, t))
        return expr if expr is not None else Const(0.0)

    def search(self, problem: SearchProblem, budget: SearchBudget | None = None, *, seed: int = 0,
               evaluator: CandidateEvaluator | None = None) -> CandidateSet:
        if evaluator is not None and not isinstance(evaluator, ErrorComplexityObjective):
            raise ValueError("SINDy supports only native_fit coupling; a custom in-search "
                             "objective cannot be applied (use the native engine or a rerank arm)")
        from pysindy.feature_library import PolynomialLibrary
        from pysindy.optimizers import STLSQ

        t0 = time.perf_counter()
        variables = list(problem.variables)
        X = np.column_stack([problem.train[v] for v in variables])
        y = np.asarray(problem.y_train, float)
        lib = PolynomialLibrary(degree=self.degree)
        theta = np.asarray(lib.fit_transform(X), dtype=float)
        powers = lib.powers_
        extra = [Call(self.FUNCTIONS[f], (Var(v),)) for f in self.functions for v in variables]
        if extra:
            with np.errstate(all="ignore"):
                cols = [np.asarray(evaluate(e, problem.train), float) * np.ones(len(y))
                        for e in extra]
            keep = [i for i, c in enumerate(cols) if np.all(np.isfinite(c))]
            extra = [extra[i] for i in keep]
            if extra:
                theta = np.column_stack([theta] + [cols[i] for i in keep])
        ev = ErrorComplexityObjective(parsimony=self.parsimony)
        ctx = ScoringContext(problem.train, y, "train", problem.grammar, problem)
        cands, parity = {}, []
        for thr in self.thresholds:
            opt = STLSQ(threshold=thr)
            opt.fit(theta, y.reshape(-1, 1))
            coefs = np.asarray(opt.coef_).ravel()
            expr = self._export(coefs[: len(powers)], powers, variables)
            for c_, e_ in zip(coefs[len(powers):], extra):
                if c_ != 0:
                    t_ = Call("mul", (Const(float(c_)), e_))
                    expr = t_ if expr == Const(0.0) else Call("add", (expr, t_))
            native = theta @ coefs
            exported = evaluate(expr, problem.train)
            parity.append(float(np.max(np.abs(native - exported))) if len(y) else 0.0)
            c = Candidate(expr, ev.score(expr, ctx), expr.complexity(problem.grammar),
                          raw=f"STLSQ(threshold={thr}) coef={coefs.tolist()}", origin="sindy")
            cands.setdefault(c.key, c)
        ordered = sorted(cands.values(), key=lambda c: (c.train.total, c.complexity, c.key))
        return CandidateSet(
            candidates=ordered, engine=self.engine_id, termination_reason="threshold_path_complete",
            budget=budget or SearchBudget(max_generations=None),
            budget_used={"evaluations": len(self.thresholds),
                         "seconds": round(time.perf_counter() - t0, 4)},
            coupling_mode="native_fit",
            trace=[{"export_parity_max_abs": parity}],
        )
