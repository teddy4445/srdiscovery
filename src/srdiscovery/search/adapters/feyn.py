"""Feyn / QLattice adapter (optional extra ``feyn``; Abzu community licence, non-commercial).

QLattice (``feyn.QLattice.auto_run``) samples graph models from a quantum-inspired
lattice and fits them by gradient descent. Models are exported with ``Model.sympify`` and
converted to the native AST (``tanh``, ``exp``, ``log``, ``sqrt`` keep their unprotected
semantics); the export is verified against ``Model.predict`` on the training rows.

Coupling: ``native_fit``; with ``rerank=True`` a Python objective rescores the returned
models (coupling ``rerank``). QLattice cannot run an expression-level objective inside
its search. Budget: ``max_generations`` maps to QLattice epochs.
"""

from __future__ import annotations

import time

import numpy as np

from ...expressions.evaluate import evaluate
from ...expressions.export import from_sympy
from ..objectives import ErrorComplexityObjective
from ..protocol import (
    BackendCapabilities,
    Candidate,
    CandidateEvaluator,
    CandidateSet,
    ScoringContext,
    SearchBudget,
    SearchProblem,
)


class FeynAdapter:
    engine_id = "feyn"

    def __init__(self, max_complexity: int = 10, criterion: str | None = "bic",
                 n_models: int = 10, rerank: bool = False, parsimony: float = 1e-3,
                 signif: int = 8, threads: int = 1, qlattice_factory=None) -> None:
        self.max_complexity = int(max_complexity)
        self.criterion = criterion
        self.n_models = int(n_models)
        self.rerank = rerank
        self.parsimony = parsimony
        self.signif = signif
        self.threads = threads
        self._factory = qlattice_factory  # test seam

    @staticmethod
    def check_available() -> None:
        import feyn  # noqa: F401

    def capabilities(self) -> BackendCapabilities:
        try:
            from importlib.metadata import version

            v = version("feyn")
        except Exception:
            v = "unavailable"
        return BackendCapabilities(
            engine_id=self.engine_id, version=v, equation_forms=("explicit_map",),
            primitives=("add", "mul", "exp", "log", "sqrt", "tanh", "square"),
            constraints=("max_complexity",), seed_control=True, budget_types=("max_generations",),
            candidate_callback=False, coupling_modes=("native_fit", "rerank"),
            export_support=("json", "sympy"), optional_dependency="feyn")

    def search(self, problem: SearchProblem, budget: SearchBudget | None = None, *, seed: int = 0,
               evaluator: CandidateEvaluator | None = None) -> CandidateSet:
        custom = evaluator is not None and not isinstance(evaluator, ErrorComplexityObjective)
        if custom and not self.rerank:
            raise ValueError("Feyn supports only native_fit coupling; set rerank=True to rescore "
                             "its final models with a custom objective")
        import pandas as pd

        t0 = time.perf_counter()
        budget = budget or SearchBudget()
        variables = list(problem.variables)
        # Feyn mangles some names (e.g. drops underscores) in sympify: use safe aliases
        alias = {v: f"v{i}" for i, v in enumerate(variables)}
        back = {a: v for v, a in alias.items()}
        out_name = "target_out"
        df = pd.DataFrame({alias[v]: np.asarray(problem.train[v], float) for v in variables})
        df[out_name] = np.asarray(problem.y_train, float)
        if self._factory is not None:
            ql = self._factory(seed)
        else:
            import feyn

            ql = feyn.QLattice(random_seed=int(seed) % (2 ** 31))
        epochs = int(budget.max_generations or 10)
        models = ql.auto_run(df, output_name=out_name, kind="regression", n_epochs=epochs,
                             max_complexity=self.max_complexity, criterion=self.criterion,
                             threads=self.threads)
        ev = evaluator if custom else ErrorComplexityObjective(parsimony=self.parsimony)
        ctx = ScoringContext(problem.train, problem.y_train, "train", problem.grammar, problem)
        cands, parity, skipped = {}, [], []
        for m in list(models)[: self.n_models]:
            try:
                import sympy as sp

                sym = m.sympify(signif=self.signif)
                sym = sym.subs({sp.Symbol(a): sp.Symbol(v) for a, v in back.items()},
                               simultaneous=True)
                expr = from_sympy(sym)
            except (ValueError, TypeError) as exc:
                skipped.append(str(exc)[:120])
                continue
            with np.errstate(all="ignore"):
                ours = np.asarray(evaluate(expr, problem.train), float) * np.ones(len(df))
            if not np.all(np.isfinite(ours)):  # e.g. unprotected log outside its domain
                skipped.append(f"nonfinite export: {sym}")
                continue
            theirs = np.asarray(m.predict(df), float)
            parity.append(float(np.max(np.abs(ours - theirs))) if len(df) else 0.0)
            c = Candidate(expr, ev.score(expr, ctx), expr.complexity(problem.grammar),
                          raw=str(sym), origin="feyn")
            cands.setdefault(c.key, c)
        ordered = sorted(cands.values(), key=lambda c: (c.train.total, c.complexity, c.key))
        return CandidateSet(
            candidates=ordered, engine=self.engine_id, termination_reason="epochs_complete",
            budget=budget, budget_used={"evaluations": len(cands), "epochs": epochs,
                                        "seconds": round(time.perf_counter() - t0, 3)},
            coupling_mode="rerank" if custom else "native_fit",
            trace=[{"export_parity_max_abs": parity, "skipped_exports": skipped,
                    "signif": self.signif}])
