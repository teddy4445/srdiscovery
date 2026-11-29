"""Evaluation context (held-out data + reference law) and evidence reports."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from ..expressions.ast import Expr
from ..expressions.models import EquationModel
from .prediction import MetricRecord, prediction_metrics
from .structure import structure_metrics


@dataclass(frozen=True)
class EvaluationContext:
    """Information reserved for evaluation: outer-test data and reference laws.

    This object is never passed to a search engine.
    """

    split: str
    bindings: Mapping[str, np.ndarray]
    y: np.ndarray | None = None
    reference: Expr | None = None
    reference_source: str = "none"
    domain: Mapping[str, np.ndarray] | None = None
    units: str = ""


@dataclass
class EvidenceReport:
    metrics: list[MetricRecord] = field(default_factory=list)
    details: dict = field(default_factory=dict)

    def records(self) -> list[dict]:
        return [m.to_dict() for m in self.metrics]

    def value(self, metric: str, scope: str | None = None, split: str | None = None):
        for m in self.metrics:
            if m.metric == metric and (scope is None or m.scope == scope) and (
                split is None or m.split == split
            ):
                return m.value
        raise KeyError(metric)


class EvidenceEvaluator:
    """Scores an equation on held-out data and against an optional reference."""

    def __init__(self, *, structure_rtol: float = 0.02) -> None:
        self.structure_rtol = structure_rtol

    def evaluate(self, model: EquationModel, ctx: EvaluationContext, *,
                 scope: str = "observed_label") -> EvidenceReport:
        rep = EvidenceReport()
        if ctx.y is not None:
            pred = model.evaluate(ctx.bindings)
            rep.metrics += prediction_metrics(pred, ctx.y, split=ctx.split, target=model.target,
                                              scope=scope, units=ctx.units)
        domain = ctx.domain if ctx.domain is not None else ctx.bindings
        recs, detail = structure_metrics(model.expression, ctx.reference, domain,
                                         target=model.target, split=ctx.split,
                                         reference_source=ctx.reference_source,
                                         rtol=self.structure_rtol)
        rep.metrics += recs
        rep.details["structure"] = detail
        return rep
