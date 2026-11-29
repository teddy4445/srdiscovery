"""Semantics-preserving simplification and equivalence measures.

Three comparisons are kept separate:

* **literal** – identical trees (operator IDs and constants);
* **canonical** – identical after semantics-preserving simplification and
  (optionally) SymPy canonicalisation with constants rounded; protected
  operators stay opaque functions so ``pdiv`` never equals ``/``;
* **numerical** – agreement of evaluations on a declared domain. An
  agreement over zero valid points is reported as ``vacuous`` (invalid test),
  never as equivalence.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .ast import Call, Const, Expr, Var
from .evaluate import evaluate
from .operators import get_operator


def _has_restricted(expr: Expr) -> bool:
    return any(isinstance(n, Call) and get_operator(n.op).domain == "restricted" for n in expr.walk())


def simplify(expr: Expr) -> Expr:
    """Local rewrites that preserve values *and* validity on finite reals."""
    if not isinstance(expr, Call):
        return expr
    args = tuple(simplify(a) for a in expr.args)
    op = expr.op
    # Constant folding uses the operator's own implementation (keeps protection).
    if all(isinstance(a, Const) for a in args):
        with np.errstate(all="ignore"):
            val = float(get_operator(op).fn(*[np.array([a.value]) for a in args
                                                   if isinstance(a, Const)])[0])
        if np.isfinite(val):
            return Const(val)
        return Call(op, args)
    if op == "add":
        a, b = args
        if isinstance(a, Const) and a.value == 0:
            return b
        if isinstance(b, Const) and b.value == 0:
            return a
    if op == "sub":
        a, b = args
        if isinstance(b, Const) and b.value == 0:
            return a
        if a == b and not _has_restricted(a):
            return Const(0.0)
        if isinstance(a, Const) and a.value == 0:
            return Call("neg", (b,))
    if op == "mul":
        a, b = args
        if isinstance(a, Const) and a.value == 1:
            return b
        if isinstance(b, Const) and b.value == 1:
            return a
        if isinstance(a, Const) and a.value == 0 and not _has_restricted(b):
            return Const(0.0)
        if isinstance(b, Const) and b.value == 0 and not _has_restricted(a):
            return Const(0.0)
        if isinstance(b, Const) and not isinstance(a, Const):
            return Call("mul", (b, a))  # constants first
    if op in ("div", "pdiv"):
        a, b = args
        if isinstance(b, Const) and b.value == 1:
            return a
    if op == "neg":
        (a,) = args
        if isinstance(a, Call) and a.op == "neg":
            return a.args[0]
    return Call(op, args)


def literal_equal(a: Expr, b: Expr) -> bool:
    return a.key() == b.key()


def _round_sig(v: float, digits: int) -> float:
    if v == 0 or not np.isfinite(v):
        return v
    return float(f"{v:.{digits}g}")


def canonical_form(expr: Expr, *, digits: int = 4) -> str:
    """Canonical string. Uses SymPy when installed, else the simplified literal key."""
    simp = simplify(expr)
    try:
        import sympy as sp

        from .export import to_sympy
    except ImportError:  # pragma: no cover - exercised only without sympy
        return simp.key()

    def round_consts(node: Expr) -> Expr:
        if isinstance(node, Const):
            return Const(_round_sig(node.value, digits))
        if isinstance(node, Call):
            return Call(node.op, tuple(round_consts(a) for a in node.args))
        return node

    sym = to_sympy(round_consts(simp))
    sym = sp.expand(sp.nsimplify(sym, rational=False, tolerance=10 ** (-digits)))
    return sp.srepr(sp.simplify(sym))


def canonical_equal(a: Expr, b: Expr, *, digits: int = 4) -> bool:
    return canonical_form(a, digits=digits) == canonical_form(b, digits=digits)


@dataclass(frozen=True)
class EquivalenceResult:
    status: str  # "equivalent" | "different" | "vacuous"
    n_valid: int
    n_total: int
    max_abs_error: float
    max_rel_error: float

    @property
    def equivalent(self) -> bool:
        return self.status == "equivalent"

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "n_valid": self.n_valid,
            "n_total": self.n_total,
            "max_abs_error": self.max_abs_error,
            "max_rel_error": self.max_rel_error,
        }


def numeric_equivalence(
    a: Expr,
    b: Expr,
    bindings: Mapping[str, np.ndarray],
    *,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    min_valid_fraction: float = 0.5,
) -> EquivalenceResult:
    """Compare two expressions on the points in ``bindings``.

    Points where either side is nonfinite are excluded; if fewer than
    ``min_valid_fraction`` remain (or none) the test is ``vacuous``.
    """
    va, vb = evaluate(a, bindings), evaluate(b, bindings)
    ok = np.isfinite(va) & np.isfinite(vb)
    n_valid, n_total = int(ok.sum()), int(ok.size)
    if n_valid == 0 or n_valid < min_valid_fraction * n_total:
        return EquivalenceResult("vacuous", n_valid, n_total, float("nan"), float("nan"))
    err = np.abs(va[ok] - vb[ok])
    scale = np.maximum(np.abs(vb[ok]), 1e-300)
    max_abs, max_rel = float(err.max()), float((err / scale).max())
    status = "equivalent" if np.all(err <= atol + rtol * np.abs(vb[ok])) else "different"
    return EquivalenceResult(status, n_valid, n_total, max_abs, max_rel)


def variables_of(expr: Expr) -> list[str]:
    return sorted({n.name for n in expr.walk() if isinstance(n, Var)})
