"""PySR adapter (optional extra ``pysr``; requires Julia).

PySR evaluates ``/``, ``log`` and ``sqrt`` without protection and treats
nonfinite losses as invalid, so its equations export to the *unprotected*
operator IDs ``div``, ``log`` and ``sqrt``. Equations are taken from
``model.equations_`` (the Pareto table) via their SymPy form.

Coupling: ``native_fit``. PySR's custom objectives must be written in Julia;
a Python expression-level objective is rejected unless ``rerank=True``, in
which case it rescoring the final Pareto table (coupling ``rerank``).

Blocker in the reference build environment: importing PySR downloads Julia
from ``julialang-s3.julialang.org``, which the sandbox proxy blocks.
"""

from __future__ import annotations

import time

import numpy as np

from ...expressions.evaluate import evaluate
from ...expressions.export import from_sympy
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

BINARY = {"add": "+", "sub": "-", "mul": "*", "div": "/", "pdiv": "/", "gp_div": "/"}
UNARY = {"sin": "sin", "cos": "cos", "tan": "tan", "exp": "exp", "pexp": "exp", "log": "log",
         "plog": "log", "gp_log": "log", "sqrt": "sqrt", "psqrt": "sqrt", "square": "square",
         "cube": "cube", "abs": "abs", "neg": "neg"}


class PySRAdapter:
    engine_id = "pysr"

    def __init__(self, populations: int = 15, loss: str | None = None, rerank: bool = False,
                 parsimony: float = 1e-3, regressor_factory=None, **pysr_kwargs) -> None:
        self.populations = populations
        self.loss = loss
        self.rerank = rerank
        self.parsimony = parsimony
        self.extra = pysr_kwargs
        self._factory = regressor_factory  # test seam; default imports pysr.PySRRegressor

    @staticmethod
    def check_available() -> None:
        import importlib.util
        import os
        import shutil

        if importlib.util.find_spec("pysr") is None:
            raise ImportError("pysr is not installed (extra 'pysr'; needs Julia)")
        julia = os.environ.get("PYTHON_JULIAPKG_EXE") or shutil.which("julia")
        if not julia:
            raise ImportError("Julia executable not found; importing PySR would download Julia "
                              "from julialang-s3.julialang.org (set PYTHON_JULIAPKG_EXE or "
                              "install Julia >= 1.10)")

    def capabilities(self) -> BackendCapabilities:
        from importlib.metadata import version

        try:
            v = version("pysr")
        except Exception:
            v = "unavailable"
        return BackendCapabilities(
            engine_id=self.engine_id, version=v, equation_forms=REDUCIBLE_FORMS,
            primitives=tuple(sorted(set(BINARY) | set(UNARY))), constraints=("maxsize",),
            seed_control=True, budget_types=("max_generations", "max_seconds"),
            candidate_callback=False, coupling_modes=("native_fit", "rerank"),
            export_support=("json", "python", "sympy"), optional_dependency="pysr")

    def operators(self, grammar_ops: list[str]) -> tuple[list[str], list[str]]:
        b, u, bad = [], [], []
        for op in grammar_ops:
            if op in BINARY:
                b.append(BINARY[op])
            elif op in UNARY:
                u.append(UNARY[op])
            else:
                bad.append(op)
        if bad:
            raise ValueError(f"PySR mapping missing for operators {bad}")
        return list(dict.fromkeys(b)), list(dict.fromkeys(u))

    def search(self, problem: SearchProblem, budget: SearchBudget | None = None, *, seed: int = 0,
               evaluator: CandidateEvaluator | None = None) -> CandidateSet:
        budget = budget or SearchBudget()
        custom = evaluator is not None and not isinstance(evaluator, ErrorComplexityObjective)
        if custom and not self.rerank:
            raise ValueError("PySR objectives must be Julia code; a Python objective can only be "
                             "applied as a rerank arm (rerank=True)")
        if self._factory is None:
            from pysr import PySRRegressor as factory
        else:
            factory = self._factory
        t0 = time.perf_counter()
        names = list(problem.variables)
        X = np.column_stack([problem.train[v] for v in names])
        y = np.asarray(problem.y_train, float)
        b, u = self.operators([o for o, w in problem.grammar.operators.items() if w > 0])
        kw = dict(niterations=budget.max_generations or 40, populations=self.populations,
                  population_size=budget.population_size, binary_operators=b,
                  unary_operators=u, maxsize=problem.grammar.max_size,
                  random_state=int(seed), deterministic=True, parallelism="serial",
                  timeout_in_seconds=budget.max_seconds, **self.extra)
        if self.loss:
            kw["elementwise_loss"] = self.loss
        model = factory(**kw)
        model.fit(X, y, variable_names=names)
        ctx = ScoringContext(problem.train, y, "train", problem.grammar, problem)
        scorer = evaluator if custom else ErrorComplexityObjective(parsimony=self.parsimony)
        cands: dict[str, Candidate] = {}
        parity, failures = [], []
        table = model.equations_
        rows = table.to_dict("records") if hasattr(table, "to_dict") else list(table)
        for i, row in enumerate(rows):
            try:
                expr = from_sympy(row["sympy_format"])
            except ValueError as exc:
                failures.append({"row": i, "reason": str(exc)})
                continue
            exported = evaluate(expr, problem.train)
            try:
                native = np.asarray(model.predict(X, index=i), dtype=float)
                ok = np.isfinite(native) & np.isfinite(exported)
                parity.append(float(np.max(np.abs(native[ok] - exported[ok]))) if ok.any() else 0.0)
            except Exception as exc:  # pragma: no cover - backend specific
                failures.append({"row": i, "reason": f"predict failed: {exc}"})
            c = Candidate(expr, scorer.score(expr, ctx), expr.complexity(problem.grammar),
                          raw=str(row.get("equation", row["sympy_format"])), origin="pysr")
            cands.setdefault(c.key, c)
        ordered = sorted(cands.values(), key=lambda c: (c.train.total, c.complexity, c.key))
        return CandidateSet(
            candidates=[c for c in ordered if c.train.valid] or ordered, engine=self.engine_id,
            termination_reason="niterations", budget=budget,
            budget_used={"seconds": round(time.perf_counter() - t0, 4)},
            coupling_mode="rerank" if custom else "native_fit",
            trace=[{"export_parity_max_abs": parity, "export_failures": failures,
                    "operators": {"binary": b, "unary": u}}],
        )
