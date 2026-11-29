"""Numerical evaluation of allowlisted expression trees."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from .ast import Call, Const, Expr, Var
from .operators import get_operator

Bindings = Mapping[str, np.ndarray]


def _n_rows(bindings: Bindings) -> int:
    for v in bindings.values():
        return int(np.shape(v)[0]) if np.ndim(v) else 1
    return 1


def compile_expr(expr: Expr) -> Callable[[Bindings], np.ndarray]:
    """Compile ``expr`` to a closure ``f(bindings) -> ndarray``.

    Only registered operators are reachable, so the closure never executes
    arbitrary code.
    """
    if isinstance(expr, Var):
        name = expr.name

        def f_var(b: Bindings) -> np.ndarray:
            try:
                return np.asarray(b[name], dtype=float)
            except KeyError as exc:
                raise KeyError(f"no binding for variable {name!r}") from exc

        return f_var
    if isinstance(expr, Const):
        value = float(expr.value)
        return lambda b: np.full(_n_rows(b), value)
    assert isinstance(expr, Call)
    fn = get_operator(expr.op).fn
    kids = [compile_expr(a) for a in expr.args]
    if len(kids) == 1:
        k0 = kids[0]
        return lambda b: fn(k0(b))
    k0, k1 = kids
    return lambda b: fn(k0(b), k1(b))


def evaluate(expr: Expr, bindings: Bindings) -> np.ndarray:
    """Evaluate ``expr``; floating point warnings are suppressed and nonfinite
    values are returned as-is so callers can flag invalid candidates."""
    with np.errstate(all="ignore"):
        out = compile_expr(expr)(bindings)
    out = np.asarray(out, dtype=float)
    n = _n_rows(bindings)
    if out.ndim == 0 or out.shape[0] != n:
        out = np.broadcast_to(out, (n,)).copy()
    return out


@dataclass(frozen=True)
class EvalOutcome:
    values: np.ndarray
    n_valid: int
    n_total: int

    @property
    def all_finite(self) -> bool:
        return self.n_valid == self.n_total

    @property
    def vacuous(self) -> bool:
        """True when no evaluation was valid (agreement would be meaningless)."""
        return self.n_valid == 0


def safe_evaluate(expr: Expr, bindings: Bindings) -> EvalOutcome:
    vals = evaluate(expr, bindings)
    finite = np.isfinite(vals)
    return EvalOutcome(vals, int(finite.sum()), int(vals.size))
