"""Export expressions to LaTeX, Python source and SymPy.

Protected operators survive conversion: in Python source they call the
explicit helper implementations, and in SymPy they become implemented
functions (``pdiv``, ``plog``...) whose numerical implementation is the same
NumPy helper. They are never rewritten to ordinary ``/`` or ``log``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

from .ast import Call, Const, Expr, Var
from .operators import PROTECTED_HELPERS, get_operator


def _const_latex(v: float) -> str:
    if v == int(v) and abs(v) < 1e6:
        return str(int(v))
    mant, _, exp = f"{v:.4g}".partition("e")
    if exp:
        return f"{mant} \\times 10^{{{int(exp)}}}"
    return mant


def to_latex(expr: Expr, symbols: Mapping[str, str] | None = None) -> str:
    symbols = symbols or {}
    if isinstance(expr, Var):
        return symbols.get(expr.name, expr.name.replace("_", "\\_"))
    if isinstance(expr, Const):
        s = _const_latex(expr.value)
        return f"\\left({s}\\right)" if expr.value < 0 else s
    assert isinstance(expr, Call)
    spec = get_operator(expr.op)
    args = [to_latex(a, symbols) for a in expr.args]
    if expr.op in ("add", "sub", "mul"):
        wrapped = [
            f"\\left({a}\\right)" if isinstance(c, Call) and c.op in ("add", "sub") and expr.op != "add"
            else a
            for a, c in zip(args, expr.args)
        ]
        if expr.op == "mul":
            return f"{wrapped[0]} \\cdot {wrapped[1]}"
        return spec.latex.format(*wrapped)
    return spec.latex.format(*args)


def to_python_source(expr: Expr) -> str:
    """Python expression source using ``np`` and the protected helpers."""
    if isinstance(expr, Var):
        return f"X[{expr.name!r}]"
    if isinstance(expr, Const):
        return repr(float(expr.value))
    assert isinstance(expr, Call)
    spec = get_operator(expr.op)
    # parenthesise operands: templates such as "({0} ** 2)" would otherwise bind a
    # negative literal as -(1.0 ** 2) (found by the export-parity property test)
    return spec.python.format(*[f"({to_python_source(a)})" for a in expr.args])


def compile_python_source(source: str) -> Callable[[Mapping[str, np.ndarray]], np.ndarray]:
    """Compile exported source with a restricted namespace (no builtins)."""
    namespace = {"np": np, "__builtins__": {}, **PROTECTED_HELPERS}
    code = compile(f"lambda X: {source}", "<srdiscovery-export>", "eval")
    return eval(code, namespace)  # noqa: S307 - source produced by to_python_source


def _sympy_functions():
    import sympy as sp
    from sympy.utilities.lambdify import implemented_function

    return sp, {name: implemented_function(name, fn) for name, fn in PROTECTED_HELPERS.items()}


def to_sympy(expr: Expr):
    """Convert to a SymPy expression (requires the ``sympy`` extra)."""
    sp, protected = _sympy_functions()

    def rec(node: Expr):
        if isinstance(node, Var):
            return sp.Symbol(node.name, real=True)
        if isinstance(node, Const):
            v = float(node.value)
            return sp.Integer(int(v)) if v == int(v) and abs(v) < 1e9 else sp.Float(v)
        assert isinstance(node, Call)
        a = [rec(x) for x in node.args]
        op = node.op
        if op == "add":
            return a[0] + a[1]
        if op == "sub":
            return a[0] - a[1]
        if op == "mul":
            return a[0] * a[1]
        if op == "div":
            return a[0] / a[1]
        if op == "neg":
            return -a[0]
        if op == "square":
            return a[0] ** 2
        if op == "cube":
            return a[0] ** 3
        if op in ("sin", "cos", "tan", "tanh", "exp", "log", "sqrt"):
            return getattr(sp, op)(a[0])
        if op == "max":
            return sp.Max(a[0], a[1])
        if op == "min":
            return sp.Min(a[0], a[1])
        if op == "abs":
            return sp.Abs(a[0])
        if op in protected:
            return protected[op](*a)
        raise KeyError(f"no SymPy mapping for operator {op!r}")

    return rec(expr)


def sympy_callable(sym_expr, variables: list[str]):
    """Lambdify a SymPy expression; protected functions use their NumPy helpers."""
    import sympy as sp

    symbols = [sp.Symbol(v, real=True) for v in variables]
    fn = sp.lambdify(symbols, sym_expr, modules=["numpy"])

    def call(X: Mapping[str, np.ndarray]) -> np.ndarray:
        args = [np.asarray(X[v], dtype=float) for v in variables]
        n = len(args[0]) if args else 1
        with np.errstate(all="ignore"):
            out = np.asarray(fn(*args), dtype=float)
        return np.broadcast_to(out, (n,)).copy() if out.ndim == 0 else out

    return call


def from_sympy(sym, *, protected: dict[str, str] | None = None) -> Expr:
    """Convert a SymPy expression into an ``Expr`` (unprotected semantics).

    ``protected`` optionally maps SymPy function names to operator IDs (e.g.
    ``{"safe_log": "log"}``). Rational powers other than 1/2 and integer
    powers beyond 3 are expanded into products/divisions; unsupported
    constructs raise ``ValueError``.
    """
    import sympy as sp

    protected = protected or {}
    funcs = {"sin": "sin", "cos": "cos", "tan": "tan", "tanh": "tanh", "exp": "exp", "log": "log",
             "Abs": "abs", **protected}

    def chain(op: str, items: list[Expr]) -> Expr:
        out = items[0]
        for it in items[1:]:
            out = Call(op, (out, it))
        return out

    def rec(e) -> Expr:
        if e.is_Symbol:
            return Var(str(e))
        if e.is_Number:
            return Const(float(e))
        if isinstance(e, sp.Add):
            return chain("add", [rec(a) for a in e.args])
        if isinstance(e, sp.Mul):
            num, den = [], []
            for a in e.args:
                if isinstance(a, sp.Pow) and a.exp.is_Number and a.exp < 0:
                    den.append(rec(a.base) if a.exp == -1 else rec(sp.Pow(a.base, -a.exp)))
                else:
                    num.append(rec(a))
            top = chain("mul", num) if num else Const(1.0)
            return Call("div", (top, chain("mul", den))) if den else top
        if isinstance(e, sp.Pow):
            b, p = e.base, e.exp
            if p == sp.Rational(1, 2):
                return Call("sqrt", (rec(b),))
            if p == 2:
                return Call("square", (rec(b),))
            if p == 3:
                return Call("cube", (rec(b),))
            if p.is_Integer and p < 0:
                return Call("div", (Const(1.0), rec(sp.Pow(b, -p))))
            if p.is_Integer and p > 3:
                return chain("mul", [rec(b)] * int(p))
            if p == sp.Rational(-1, 2):
                return Call("div", (Const(1.0), Call("sqrt", (rec(b),))))
            raise ValueError(f"unsupported power {e}")
        name = type(e).__name__
        if name in funcs and len(e.args) == 1:
            return Call(funcs[name], (rec(e.args[0]),))
        raise ValueError(f"unsupported SymPy construct {e!r}")

    return rec(sp.sympify(sym))
