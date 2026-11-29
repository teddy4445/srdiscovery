"""Candidate objectives and coefficient fitting."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..expressions.ast import Call, Const, Expr, set_constants
from ..expressions.evaluate import evaluate
from .protocol import ScoreBreakdown, ScoringContext


def nmse(pred: np.ndarray, y: np.ndarray) -> float:
    var = float(np.var(y))
    mse = float(np.mean((pred - y) ** 2))
    return mse / var if var > 0 else mse


def _invalid(status: str, reason: str, complexity: float, elapsed: float) -> ScoreBreakdown:
    return ScoreBreakdown(
        total=float("inf"), status=status, terms={"complexity": complexity},
        flags=[status], resources={"evaluations": 1, "seconds": elapsed}, reason=reason,
    )


@dataclass
class ErrorComplexityObjective:
    """Default objective: ``NMSE + parsimony * complexity`` (lower is better)."""

    parsimony: float = 1e-3
    objective_id: str = "nmse_plus_parsimony/v1"

    def score(self, equation: Expr, context: ScoringContext) -> ScoreBreakdown:
        t0 = time.perf_counter()
        cx = equation.complexity(context.grammar)
        try:
            pred = evaluate(equation, context.bindings)
        except Exception as exc:  # unsupported operator / missing binding
            return _invalid("error", f"{type(exc).__name__}: {exc}", cx, time.perf_counter() - t0)
        if not np.all(np.isfinite(pred)):
            return _invalid("invalid_nonfinite", "nonfinite prediction on "
                            f"{int((~np.isfinite(pred)).sum())} of {pred.size} points",
                            cx, time.perf_counter() - t0)
        mse = float(np.mean((pred - context.y) ** 2))
        err = nmse(pred, context.y)
        total = err + self.parsimony * cx
        return ScoreBreakdown(
            total=total,
            terms={"mse": mse, "nmse": err, "complexity": cx, "parsimony_penalty": self.parsimony * cx},
            resources={"evaluations": 1, "seconds": time.perf_counter() - t0},
        )


def _lstsq_affine(f: np.ndarray, y: np.ndarray, with_a: bool, with_b: bool):
    if with_a and with_b:
        A = np.column_stack([np.ones_like(f), f])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        return float(coef[0]), float(coef[1])
    if with_b:
        denom = float(f @ f)
        return 0.0, (float(f @ y) / denom if denom > 0 else 1.0)
    if with_a:
        return float(np.mean(y - f)), 1.0
    return 0.0, 1.0


def fit_affine(expr: Expr, f: np.ndarray, y: np.ndarray) -> tuple[Expr, np.ndarray]:
    """Linear-scaling coefficient fit with a BIC parsimony test.

    Tries ``f``, ``b*f``, ``a+f`` and ``a+b*f`` and keeps the form with the
    lowest BIC ``n*log(mse) + p*log(n)`` (ties go to the simpler form), so an
    intercept or scale is only added when it explains more than noise.
    Returns the (possibly wrapped) expression and its training predictions.
    """
    n = max(len(y), 2)
    floor = 1e-30 * max(float(np.var(y)), 1e-300) + 1e-300
    best = None
    for with_a, with_b in [(False, False), (False, True), (True, False), (True, True)]:
        a, b = _lstsq_affine(f, y, with_a, with_b)
        pred = a + b * f
        mse = float(np.mean((pred - y) ** 2))
        if not np.isfinite(mse):
            continue
        bic = n * np.log(max(mse, floor)) + (int(with_a) + int(with_b)) * np.log(n)
        if best is None or bic < best[0] - 1e-9:
            best = (bic, with_a, with_b, a, b, pred)
    if best is None:
        return expr, f
    _, with_a, with_b, a, b, pred = best
    out = expr
    if with_b:
        out = Call("mul", (Const(b), out))
    if with_a:
        out = Call("add", (Const(a), out))
    return out, pred


def refine_constants(expr: Expr, bindings: Mapping[str, np.ndarray], y: np.ndarray,
                     *, max_nfev: int = 200) -> Expr:
    """Least-squares refinement of every constant in ``expr`` (keeps IDs).

    Returns the original expression if refinement fails or does not improve
    the training MSE.
    """
    from scipy.optimize import least_squares

    consts = expr.constants()
    if not consts:
        return expr
    x0 = np.array([c.value for c in consts], dtype=float)

    def resid(theta: np.ndarray) -> np.ndarray:
        r = evaluate(set_constants(expr, list(theta)), bindings) - y
        return np.where(np.isfinite(r), r, 1e6)

    base = resid(x0)
    try:
        res = least_squares(resid, x0, max_nfev=max_nfev, method="trf")
    except Exception:
        return expr
    if not np.all(np.isfinite(res.x)) or float(res.fun @ res.fun) >= float(base @ base):
        return expr
    return set_constants(expr, list(res.x))


LOSSES = ("nmse", "mse", "mae", "mixed_norm", "mse_mae_max")


@dataclass
class LossObjective:
    """Configurable error term (the loss insertion point of feature-group search).

    ``mixed_norm`` is ``0.5*||e||_1 + 0.5*||e||_2 / ||e||_inf`` (after
    SciMED). ``mse_mae_max`` is ``MSE + MAE + max(y - y_pred)`` (signed maximum).
    The ``nmse`` term is always reported.
    """

    loss: str = "nmse"
    parsimony: float = 1e-3
    objective_id: str = "loss_plus_parsimony/v1"

    def __post_init__(self) -> None:
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}")

    def score(self, equation: Expr, context: ScoringContext) -> ScoreBreakdown:
        base = ErrorComplexityObjective(self.parsimony).score(equation, context)
        if not base.valid or self.loss == "nmse":
            return base
        e = evaluate(equation, context.bindings) - context.y
        if self.loss == "mse":
            err = float(np.mean(e ** 2))
        elif self.loss == "mae":
            err = float(np.mean(np.abs(e)))
        elif self.loss == "mse_mae_max":
            err = float(np.mean(e ** 2) + np.mean(np.abs(e)) + np.max(-e))
        else:
            inf = float(np.max(np.abs(e)))
            err = 0.5 * float(np.sum(np.abs(e))) + (0.5 * float(np.linalg.norm(e)) / inf
                                                     if inf > 0 else 0.0)
        cx = base.terms["complexity"]
        return ScoreBreakdown(err + self.parsimony * cx,
                              terms={**base.terms, f"loss_{self.loss}": err},
                              resources=base.resources)


@dataclass
class ConstrainedObjective:
    """Hard structural filter around another objective (``must_include`` features)."""

    inner: Any
    must_include: tuple[str, ...] = ()
    objective_id: str = "constrained/v1"

    def score(self, equation: Expr, context: ScoringContext) -> ScoreBreakdown:
        missing = [f for f in self.must_include if f not in equation.variables()]
        if missing:
            return ScoreBreakdown(float("inf"), "constraint_violation",
                                  {"complexity": equation.complexity(context.grammar)},
                                  ["constraint_violation"], {"evaluations": 0},
                                  f"missing required features {missing}")
        return self.inner.score(equation, context)
