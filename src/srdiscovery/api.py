"""Public Python API.

``fit`` performs direct SR on arrays; ``fit_observations`` and
``fit_dynamics`` work on ``ObservationSet`` objects with an explicit
outer test split; ``run_study``/``resume_study``/``load_run`` drive studies;
``load_fit`` and ``generate_report`` work purely from saved artifacts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .data.schema import ObservationSet, VariableSpec
from .data.split import SplitPlan, make_split
from .evaluation.evidence import EvaluationContext, EvidenceEvaluator
from .experiments.artifacts import load_discovery, write_discovery_artifacts
from .experiments.report import generate_report
from .experiments.runner import RunManifest, load_run, resume_study, run_study
from .expressions.ast import Expr
from .expressions.models import EquationModel, EquationSystem
from .expressions.operators import Grammar
from .expressions.parse import parse
from .search.protocol import Candidate, CandidateEvaluator, SearchBudget
from .search.selection import SelectionPolicy
from .workflows.direct import DiscoveryResult, SearchSettings, run_direct
from .workflows.dynamics import run_dynamics

__all__ = [
    "FitResult",
    "RunManifest",
    "fit",
    "fit_dynamics",
    "fit_observations",
    "generate_report",
    "load_fit",
    "load_run",
    "resume_study",
    "run_study",
]


@dataclass
class FitResult:
    """Result of a fit: the selected equation, the candidate archive and evidence."""

    best_equation: EquationModel | EquationSystem
    candidates: list[Candidate] | list[dict]
    metrics: list[dict]
    split: SplitPlan | None = None
    result: DiscoveryResult | None = None
    path: Path | None = None

    def predict(self, X: Any) -> np.ndarray | dict[str, np.ndarray]:
        """Evaluate the equation (for systems: the state derivatives)."""
        if isinstance(self.best_equation, EquationSystem):
            if not isinstance(X, Mapping):
                arr = np.asarray(X, dtype=float)
                X = {v: arr[:, i] for i, v in enumerate(self.best_equation.states)}
            return self.best_equation.evaluate(X)
        return self.best_equation.evaluate(X)

    def simulate(self, y0: Sequence[float], t: np.ndarray, **solver):
        from .dynamics.simulators import SimulationContext, Simulator

        if not isinstance(self.best_equation, EquationSystem):
            raise TypeError("simulate() needs an equation system")
        return Simulator().rollout(self.best_equation, SimulationContext(y0, np.asarray(t), **solver))

    def evaluate(self, X: Any, y: np.ndarray, *, reference: str | Expr | None = None,
                 split: str = "heldout") -> list[dict]:
        """Evidence on held-out data; ``reference`` is used only here."""
        if not isinstance(self.best_equation, EquationModel):
            raise TypeError("evaluate() supports explicit maps; use the dynamics report for systems")
        ref = parse(reference) if isinstance(reference, str) else reference
        eqm = self.best_equation
        bindings = X if isinstance(X, Mapping) else {
            v: np.asarray(X, dtype=float).reshape(len(y), -1)[:, i] for i, v in enumerate(eqm.variables)}
        ctx = EvaluationContext(split, bindings, np.asarray(y, float), ref,
                                "user-supplied reference" if ref is not None else "none")
        return EvidenceEvaluator().evaluate(eqm, ctx).records()

    def save(self, path: str | Path, **manifest) -> Path:
        if self.result is None:
            raise RuntimeError("this result was loaded from disk and is already saved")
        p = Path(path)
        write_discovery_artifacts(p, self.result, manifest=manifest or None)
        self.path = p
        return p

    def summary(self) -> str:
        return str(self.best_equation)

    @property
    def details(self) -> dict:
        """Workflow-specific diagnostics (gates, reconstruction, teacher, graph terms …)."""
        return dict(getattr(self.result, "details", None) or {})

    def to_sympy(self):
        """The selected equation as SymPy (a dict per state for systems; ``sympy`` extra)."""
        eq = self.best_equation
        if isinstance(eq, EquationSystem):
            return {k: m.to_sympy() for k, m in eq.equations.items()}
        return eq.to_sympy()

    def to_latex(self) -> str:
        return self.best_equation.to_latex()


def _settings(engine, grammar, seed, budget, selection, engine_options) -> SearchSettings:
    if isinstance(grammar, dict) or grammar is None:
        grammar = Grammar.from_dict(grammar)
    if isinstance(budget, dict) or budget is None:
        budget = SearchBudget.from_dict(budget)
    if isinstance(selection, dict) or selection is None:
        selection = SelectionPolicy.from_dict(selection)
    return SearchSettings(engine=engine, engine_options=dict(engine_options or {}), grammar=grammar,
                          budget=budget, selection=selection, seed=int(seed))


def _wrap(res: DiscoveryResult) -> FitResult:
    cands = [c for cs in res.candidate_sets.values() for c in cs.candidates]
    return FitResult(res.model, cands, res.metric_records(), res.split, res)


def fit(
    X: Any,
    y: Any,
    *,
    engine: str = "native_gp",
    grammar: Grammar | dict | None = None,
    seed: int = 0,
    budget: SearchBudget | dict | None = None,
    variable_names: Sequence[str] | None = None,
    target_name: str = "y",
    validation_fraction: float = 0.25,
    selection: SelectionPolicy | dict | None = None,
    engine_options: dict | None = None,
    evaluator: CandidateEvaluator | None = None,
) -> FitResult:
    """Direct SR on in-memory data.

    ``X`` may be a 2-D array, a mapping of name -> 1-D array, or a
    ``pyarrow.Table``. A seeded validation partition (``validation_fraction``)
    is held out from ``X`` for selection; keep your outer test data separate
    and score it with ``FitResult.evaluate``.
    """
    if isinstance(X, Mapping):
        cols = {k: np.asarray(v, dtype=float) for k, v in X.items()}
    elif hasattr(X, "column_names"):
        cols = {k: np.asarray(X.column(k).to_numpy(), dtype=float) for k in X.column_names}
    else:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        names = list(variable_names or [f"x{i}" for i in range(arr.shape[1])])
        if len(names) != arr.shape[1]:
            raise ValueError("variable_names does not match the number of columns")
        cols = {n: arr[:, i] for i, n in enumerate(names)}
    if variable_names is not None and isinstance(X, Mapping):
        cols = {k: cols[k] for k in variable_names}
    y = np.asarray(y, dtype=float)
    obs = ObservationSet(
        variables=[VariableSpec(k, "input") for k in cols] + [VariableSpec(target_name, "target")],
        columns={**cols, target_name: y},
        sample_ids=np.array([f"row{i}" for i in range(len(y))]),
        dataset_id="in_memory",
    )
    split = make_split(obs, policy="random_rows",
                       fractions={"train": 1 - validation_fraction, "validation": validation_fraction,
                                  "test": 0.0}, seed=seed)
    res = run_direct(obs, split, target=target_name, inputs=list(cols),
                     settings=_settings(engine, grammar, seed, budget, selection, engine_options),
                     evaluator=evaluator)
    return _wrap(res)


def fit_observations(
    obs: ObservationSet,
    *,
    target: str,
    inputs: Sequence[str] | None = None,
    split: SplitPlan | None = None,
    split_policy: str | None = None,
    fractions: Mapping[str, float] | None = None,
    engine: str = "native_gp",
    grammar: Grammar | dict | None = None,
    seed: int = 0,
    budget: SearchBudget | dict | None = None,
    selection: SelectionPolicy | dict | None = None,
    engine_options: dict | None = None,
    reference: str | Expr | None = None,
    reference_source: str = "user-supplied reference",
    evaluator: CandidateEvaluator | None = None,
) -> FitResult:
    """Direct SR with an explicit train/validation/test split.

    ``reference`` (a known law) is routed only to the evaluation context.
    """
    split = split or make_split(obs, policy=split_policy, fractions=fractions, seed=seed)
    ref = parse(reference) if isinstance(reference, str) else reference
    res = run_direct(obs, split, target=target, inputs=inputs,
                     settings=_settings(engine, grammar, seed, budget, selection, engine_options),
                     evaluator=evaluator, reference=ref,
                     reference_source=reference_source if ref is not None else "none")
    return _wrap(res)


def fit_dynamics(
    obs: ObservationSet,
    *,
    states: Sequence[str] | None = None,
    split: SplitPlan | None = None,
    fractions: Mapping[str, float] | None = None,
    engine: str = "native_gp",
    grammar: Grammar | dict | None = None,
    seed: int = 0,
    budget: SearchBudget | dict | None = None,
    selection: SelectionPolicy | dict | None = None,
    engine_options: dict | None = None,
    calibration: str = "none",
    solver: Mapping | None = None,
    reference: Mapping[str, str | Expr] | None = None,
    reference_source: str = "user-supplied reference",
    include_time: bool = False,
) -> FitResult:
    """Recover an ODE system from trajectories with a grouped (per-trajectory) split."""
    split = split or make_split(obs, policy="grouped", fractions=fractions, seed=seed)
    ref = {k: parse(v) if isinstance(v, str) else v for k, v in (reference or {}).items()}
    res = run_dynamics(obs, split, states=states,
                       settings=_settings(engine, grammar, seed, budget, selection, engine_options),
                       calibration=calibration, solver=solver, reference=ref or None,
                       reference_source=reference_source if ref else "none",
                       include_time=include_time)
    return _wrap(res)


def load_fit(path: str | Path) -> FitResult:
    """Reload a saved fit (or completed trial attempt) without running search."""
    art = load_discovery(path)
    split = SplitPlan.from_dict(art["details"]["split"])
    return FitResult(art["model"], art["candidates"], art["metrics"], split, None, Path(path))
