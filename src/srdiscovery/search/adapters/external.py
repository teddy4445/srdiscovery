"""Adapters for externally installed SR systems: GP-GOMEA and AI Feynman.

Both systems return equation *strings*; the adapters parse them through SymPy into the
library AST (``from_sympy``), evaluate the parsed AST on the training rows, and report
the export parity against the backend's own predictions where the backend exposes
them. Coupling is ``native_fit`` (neither system accepts a Python objective).

Availability in the reference build environment:

* GP-GOMEA (``pyGPGOMEA``) is a C++ extension built from source; it is not on PyPI and
  github.com is blocked by the sandbox proxy.
* AI Feynman (``aifeynman``) needs PyTorch (download.pytorch.org blocked) and a
  Fortran compiler for its brute-force step.

The run paths are therefore exercised only with fake backends in
``tests/contracts/test_adapters.py``; a real run needs the backend installed.
"""

from __future__ import annotations

import importlib.util
import time

import numpy as np

from ...expressions.evaluate import evaluate
from ...expressions.export import from_sympy
from ..objectives import ErrorComplexityObjective
from ..protocol import (
    REDUCIBLE_FORMS,
    BackendCapabilities,
    Candidate,
    CandidateSet,
    ScoringContext,
    SearchBudget,
)


def _parse(text: str, names: list[str]):
    import sympy as sp

    local = {f"x{i}": sp.Symbol(n, real=True) for i, n in enumerate(names)}
    local.update({n: sp.Symbol(n, real=True) for n in names})
    return from_sympy(sp.sympify(text, locals=local))


class _StringBackendAdapter:
    engine_id = "external"
    module = ""
    reason = ""

    def __init__(self, parsimony: float = 1e-3, runner=None, **options) -> None:
        self.parsimony = parsimony
        self.options = options
        self._runner = runner  # test seam: (X, y, names, budget, seed, **options) -> list

    @classmethod
    def check_available(cls) -> None:
        if importlib.util.find_spec(cls.module) is None:
            raise ImportError(cls.reason)

    def capabilities(self) -> BackendCapabilities:
        from importlib.metadata import version

        try:
            v = version(self.module)
        except Exception:
            v = "unavailable"
        return BackendCapabilities(
            engine_id=self.engine_id, version=v, equation_forms=REDUCIBLE_FORMS,
            primitives=("add", "sub", "mul", "div"), seed_control=True,
            budget_types=("max_generations", "max_seconds"), coupling_modes=("native_fit",),
            export_support=("json", "python", "sympy"), optional_dependency=self.module)

    def _run(self, X, y, names, budget, seed):  # pragma: no cover - needs the backend
        raise NotImplementedError

    def search(self, problem, budget: SearchBudget | None = None, *, seed: int = 0,
               evaluator=None) -> CandidateSet:
        budget = budget or SearchBudget()
        if evaluator is not None and not isinstance(evaluator, ErrorComplexityObjective):
            raise ValueError(f"{self.engine_id} cannot use a Python objective (native_fit only)")
        t0 = time.perf_counter()
        names = list(problem.variables)
        X = np.column_stack([problem.train[v] for v in names])
        y = np.asarray(problem.y_train, float)
        run = self._runner or self._run
        results = run(X, y, names, budget, seed, **self.options) if self._runner else \
            run(X, y, names, budget, seed)
        ctx = ScoringContext(problem.train, y, "train", problem.grammar, problem)
        scorer = ErrorComplexityObjective(parsimony=self.parsimony)
        cands, parity, failures = {}, [], []
        for i, item in enumerate(results):
            text, pred = (item if isinstance(item, tuple) else (item, None))
            try:
                expr = _parse(str(text), names)
            except Exception as exc:
                failures.append({"index": i, "text": str(text), "reason": str(exc)})
                continue
            with np.errstate(all="ignore"):
                ex = np.broadcast_to(np.asarray(evaluate(expr, problem.train), float), y.shape)
            if pred is not None:
                pred = np.asarray(pred, float)
                ok = np.isfinite(pred) & np.isfinite(ex)
                parity.append(float(np.max(np.abs(pred[ok] - ex[ok]))) if ok.any() else 0.0)
            c = Candidate(expr, scorer.score(expr, ctx), expr.complexity(problem.grammar),
                          raw=str(text), origin=self.engine_id)
            cands.setdefault(c.key, c)
        out = sorted(cands.values(), key=lambda c: (c.train.total, c.complexity, c.key))
        return CandidateSet(out, self.engine_id, "backend_finished", budget,
                            {"seconds": round(time.perf_counter() - t0, 4)}, "native_fit",
                            trace=[{"export_parity_max_abs": parity, "parse_failures": failures}])


class GPGOMEAAdapter(_StringBackendAdapter):
    """GP-GOMEA via ``pyGPGOMEA.GPGOMEARegressor`` (Virgolin et al.)."""

    engine_id = "gpgomea"
    module = "pyGPGOMEA"
    reason = ("pyGPGOMEA is not installed: it is a C++ extension built from "
              "github.com/marcovirgolin/GP-GOMEA (not on PyPI)")

    def _run(self, X, y, names, budget, seed):  # pragma: no cover - needs the backend
        from pyGPGOMEA import GPGOMEARegressor

        kw = {"gomea": True, "functions": "+_-_*_p/", "generations":
              budget.max_generations or -1, "popsize": budget.population_size,
              "time": budget.max_seconds or -1, "seed": int(seed), "silent": True,
              **self.options}
        m = GPGOMEARegressor(**kw).fit(X, y)
        return [(m.get_model(), m.predict(X))]


class AIFeynmanAdapter(_StringBackendAdapter):
    """AI Feynman 2.0 via ``aifeynman.run_aifeynman`` (Udrescu et al.); reads the
    Pareto solution file it writes and returns every expression in it."""

    engine_id = "aifeynman"
    module = "aifeynman"
    reason = ("aifeynman is not installed: it needs PyTorch and a Fortran compiler "
              "(download.pytorch.org is blocked in the build sandbox)")

    def _run(self, X, y, names, budget, seed):  # pragma: no cover - needs the backend
        import tempfile
        from pathlib import Path

        import aifeynman

        with tempfile.TemporaryDirectory() as tmp:
            np.savetxt(Path(tmp) / "data.txt", np.column_stack([X, y]))
            aifeynman.run_aifeynman(tmp + "/", "data.txt",
                                    int(self.options.get("BF_try_time", 60)),
                                    self.options.get("BF_ops_file_type", "14ops.txt"),
                                    polyfit_deg=int(self.options.get("polyfit_deg", 3)),
                                    NN_epochs=int(self.options.get("NN_epochs", 500)),
                                    vars_name=list(names) + ["y"])
            sol = Path("results") / "solution_data.txt"
            lines = sol.read_text().splitlines() if sol.is_file() else []
        return [ln.split()[-1] for ln in lines if ln.strip()]
