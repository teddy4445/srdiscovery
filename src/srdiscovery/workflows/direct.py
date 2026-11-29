"""Direct symbolic regression on tabular observations."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .._version import __version__
from ..data.schema import ObservationSet
from ..data.split import SplitPlan
from ..evaluation.evidence import EvaluationContext, EvidenceEvaluator
from ..evaluation.prediction import MetricRecord, prediction_metrics
from ..expressions.ast import Expr
from ..expressions.models import EquationModel, EquationSystem
from ..expressions.operators import Grammar
from ..plugins import registry
from ..search.objectives import ErrorComplexityObjective
from ..search.protocol import (
    CandidateEvaluator,
    CandidateSet,
    ScoringContext,
    SearchBudget,
    SearchProblem,
)
from ..search.selection import SelectionPolicy


@dataclass
class SearchSettings:
    engine: str = "native_gp"
    engine_options: dict[str, Any] = field(default_factory=dict)
    grammar: Grammar = field(default_factory=Grammar)
    budget: SearchBudget = field(default_factory=SearchBudget)
    selection: SelectionPolicy = field(default_factory=SelectionPolicy)
    seed: int = 0

    def to_dict(self) -> dict:
        return {
            "engine": self.engine,
            "engine_options": dict(self.engine_options),
            "grammar": self.grammar.to_dict(),
            "budget": self.budget.to_dict(),
            "selection": self.selection.to_dict(),
            "seed": self.seed,
        }


@dataclass
class DiscoveryResult:
    """Outcome of a discovery workflow, independent of how it is persisted."""

    kind: str  # "direct" | "dynamics"
    model: EquationModel | EquationSystem
    candidate_sets: dict[str, CandidateSet]
    selected: dict[str, int]
    split: SplitPlan
    metrics: list[MetricRecord]
    settings: SearchSettings
    details: dict = field(default_factory=dict)
    data_fingerprint: str = ""
    dataset: dict = field(default_factory=dict)
    runtime_seconds: float = 0.0
    package_version: str = __version__

    def metric_records(self) -> list[dict]:
        return [m.to_dict() for m in self.metrics]


def select_candidate(cs: CandidateSet, val_ctx: ScoringContext | None, evaluator: CandidateEvaluator,
                     policy: SelectionPolicy) -> int:
    """Score candidates on validation (if available) and apply ``policy``."""
    if val_ctx is not None:
        for c in cs.candidates:
            c.validation = evaluator.score(c.expression, val_ctx)
    elif policy.partition == "validation" and policy.policy != "best_train":
        policy = SelectionPolicy("best_train", "train")
    return policy.select(cs.candidates)


def run_direct(
    obs: ObservationSet,
    split: SplitPlan,
    *,
    target: str,
    inputs: Sequence[str] | None = None,
    settings: SearchSettings | None = None,
    evaluator: CandidateEvaluator | None = None,
    reference: Expr | None = None,
    reference_source: str = "none",
    structure_rtol: float = 0.02,
    eval_extra: Mapping[str, np.ndarray] | None = None,
    transform: dict | None = None,
    answer_disclosed: bool = False,
) -> DiscoveryResult:
    """Fit on ``train``, select on ``validation``, evaluate on ``test``.

    ``reference`` (a known law) goes only to the evaluation context.
    ``eval_extra`` holds full-length columns that only evaluation may see
    (e.g. clean values of masked variables, needed to evaluate a reference).
    ``transform`` is a fitted-transform record the equation depends on.
    """
    t0 = time.perf_counter()
    settings = settings or SearchSettings()
    split.check_covers(obs)
    inputs = list(inputs) if inputs is not None else obs.ids_with_role("input")
    m_tr, m_va, m_te = (split.mask(obs, p) for p in ("train", "validation", "test"))
    y = obs.columns[target]
    has_val = bool(m_va.any())
    problem = SearchProblem(
        train=obs.bindings(inputs, m_tr), y_train=y[m_tr], variables=tuple(inputs), target=target,
        validation=obs.bindings(inputs, m_va) if has_val else None,
        y_validation=y[m_va] if has_val else None,
        grammar=settings.grammar, units={v: obs.var(v).units for v in inputs},
        answer_disclosed=answer_disclosed,
    )
    engine = registry.create_engine(settings.engine, settings.engine_options)
    evaluator_used = evaluator or ErrorComplexityObjective(
        parsimony=float(settings.engine_options.get("parsimony", 1e-3)))
    cs = engine.search(problem, settings.budget, seed=settings.seed, evaluator=evaluator)
    val_ctx = (ScoringContext(problem.validation, problem.y_validation, "validation",
                              settings.grammar, problem) if has_val else None)
    idx = select_candidate(cs, val_ctx, evaluator_used, settings.selection)
    chosen = cs.candidates[idx]
    domain = {v: (float(np.min(obs.columns[v][m_tr])), float(np.max(obs.columns[v][m_tr])))
              for v in inputs}
    model = EquationModel(
        expression=chosen.expression, target=target, variables=tuple(inputs),
        model_form="explicit_map", units={v: obs.var(v).units for v in [*inputs, target]},
        domain=domain, transform=transform,
        metadata={"engine": cs.engine, "coupling_mode": cs.coupling_mode, "seed": settings.seed,
                  "raw": chosen.raw, "selection": settings.selection.to_dict(),
                  "fitted_on": "train", "selected_on": "validation" if has_val else "train"},
    )
    units = obs.var(target).units
    metrics: list[MetricRecord] = []
    for part, mask in (("train", m_tr), ("validation", m_va)):
        if mask.any():
            metrics += prediction_metrics(model.evaluate(obs.bindings(inputs, mask)), y[mask],
                                          split=part, target=target, units=units)
    details: dict = {}
    if m_te.any():
        test_b = obs.bindings(inputs, m_te)
        domain_te = {**test_b, **{k: np.asarray(v)[m_te] for k, v in (eval_extra or {}).items()}}
        ctx = EvaluationContext("test", test_b, y[m_te], reference, reference_source,
                                domain=domain_te, units=units)
        rep = EvidenceEvaluator(structure_rtol=structure_rtol).evaluate(model, ctx)
        metrics += rep.metrics
        details.update(rep.details)
    else:
        details["test"] = "no outer test partition"
    runtime = time.perf_counter() - t0
    metrics += _cost_metrics(model.complexity(), runtime, cs.budget_used.get("evaluations"), target)
    return DiscoveryResult(
        kind="direct", model=model, candidate_sets={target: cs}, selected={target: idx}, split=split,
        metrics=metrics, settings=settings, details=details, data_fingerprint=obs.fingerprint(),
        dataset={"dataset_id": obs.dataset_id, "version": obs.version, "n_rows": len(obs),
                 "variables": [v.to_dict() for v in obs.variables],
                 "lineage": obs.lineage.to_dict()},
        runtime_seconds=runtime,
    )


def _cost_metrics(complexity: float, runtime: float, evals, target: str) -> list[MetricRecord]:
    return [
        MetricRecord("complexity", float(complexity), "structure_cost", "all", target,
                     reference_source="model"),
        MetricRecord("runtime_seconds", float(runtime), "cost", "all", target, units="s",
                     reference_source="measured"),
        MetricRecord("search_evaluations", float(evals) if evals is not None else None, "cost", "all",
                     target, reference_source="measured"),
    ]


def predict(model: EquationModel, X: Mapping[str, np.ndarray] | np.ndarray) -> np.ndarray:
    return model.evaluate(X)
