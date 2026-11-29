"""Structural comparison of a model with a reference law (evaluation only)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ..expressions.ast import Expr
from ..expressions.normalize import canonical_equal, literal_equal, numeric_equivalence
from .prediction import MetricRecord
from .tree_distance import canonical_ted, expression_tree_distance, literal_ted


def structure_metrics(model: Expr, reference: Expr | None, domain: Mapping[str, np.ndarray], *,
                      target: str, split: str, reference_source: str, rtol: float = 0.02,
                      atol: float = 1e-8) -> tuple[list[MetricRecord], dict]:
    """Literal, canonical and numerical agreement reported as separate metrics.

    ``structure_recovered`` is 1 when the model is numerically equivalent to
    the reference on ``domain`` within ``rtol``/``atol``; a vacuous comparison
    (no valid points) is reported as unavailable, never as recovery.
    """
    if reference is None:
        reason = "no reference law for this problem"
        recs = [MetricRecord(m, None, "structure", split, target, reference_source="none",
                             unavailable_reason=reason)
                for m in ("structure_recovered", "literal_match", "canonical_match", "literal_ted",
                          "canonical_ted")]
        return recs, {"status": "unavailable", "reason": reason}
    missing = sorted(set(reference.variables()) - set(domain))
    if missing:
        reason = f"reference uses variables absent from the evaluation domain: {missing}"
        recs = [MetricRecord(m, None, "structure", split, target, reference_source=reference_source,
                             unavailable_reason=reason)
                for m in ("structure_recovered", "literal_match", "canonical_match")]
        recs += [MetricRecord("literal_ted", float(literal_ted(model, reference)), "structure",
                              split, target, reference_source=reference_source),
                 MetricRecord("canonical_ted", float(canonical_ted(model, reference)), "structure",
                              split, target, reference_source=reference_source)]
        return recs, {"status": "unavailable", "reason": reason, "reference": str(reference)}
    eq = numeric_equivalence(model, reference, domain, rtol=rtol, atol=atol)
    try:
        canon = float(canonical_equal(model, reference))
        canon_reason = None
    except Exception as exc:  # sympy missing or conversion failure
        canon, canon_reason = None, f"canonical comparison unavailable: {exc}"
    lit = float(literal_equal(model, reference))
    rec_val = None if eq.status == "vacuous" else float(eq.equivalent)
    recs = [
        MetricRecord("structure_recovered", rec_val, "structure", split, target,
                     reference_source=reference_source, n=eq.n_valid,
                     unavailable_reason="vacuous comparison: no valid evaluations"
                     if eq.status == "vacuous" else None),
        MetricRecord("max_rel_error", eq.max_rel_error if eq.status != "vacuous" else None,
                     "structure", split, target, reference_source=reference_source, n=eq.n_valid),
        MetricRecord("literal_match", lit, "structure", split, target,
                     reference_source=reference_source),
        MetricRecord("canonical_match", canon, "structure", split, target,
                     reference_source=reference_source, unavailable_reason=canon_reason),
        MetricRecord("literal_ted", float(literal_ted(model, reference)), "structure", split,
                     target, reference_source=reference_source),
        MetricRecord("canonical_ted", float(canonical_ted(model, reference)), "structure", split,
                     target, reference_source=reference_source),
        MetricRecord("expression_tree_distance", expression_tree_distance(model, reference),
                     "structure", split, target, reference_source=reference_source),
    ]
    detail = {"reference": str(reference), "model": str(model), "equivalence": eq.to_dict(),
              "rtol": rtol, "atol": atol}
    return recs, detail
