"""Whitelist parser from infix strings to ``Expr`` trees.

Only numeric literals, names, ``+ - * / **`` and calls to registered
operators are accepted. ``/`` maps to ordinary ``div``; protected division
must be written explicitly as ``pdiv(a, b)``. ``x ** 2`` and ``x ** 3`` map
to ``square``/``cube``; other powers are rejected.
"""

from __future__ import annotations

import ast as pyast

from .ast import Call, Const, Expr, Var
from .operators import get_operator, operator_names

_BINOPS = {pyast.Add: "add", pyast.Sub: "sub", pyast.Mult: "mul", pyast.Div: "div"}


class ExpressionSyntaxError(ValueError):
    pass


def parse(text: str, *, variables: list[str] | None = None) -> Expr:
    """Parse ``text`` into an expression tree.

    ``variables`` optionally restricts the allowed variable names.
    """
    try:
        tree = pyast.parse(text.strip(), mode="eval")
    except SyntaxError as exc:
        raise ExpressionSyntaxError(f"cannot parse {text!r}: {exc.msg}") from exc
    allowed = set(variables) if variables is not None else None
    return _convert(tree.body, allowed)


def _convert(node: pyast.AST, allowed: set[str] | None) -> Expr:
    if isinstance(node, pyast.Constant) and isinstance(node.value, int | float) and not isinstance(
        node.value, bool
    ):
        return Const(float(node.value))
    if isinstance(node, pyast.Name):
        if node.id in operator_names():
            raise ExpressionSyntaxError(f"operator name {node.id!r} used as a variable")
        if allowed is not None and node.id not in allowed:
            raise ExpressionSyntaxError(f"unknown variable {node.id!r}; allowed: {sorted(allowed)}")
        return Var(node.id)
    if isinstance(node, pyast.UnaryOp):
        operand = _convert(node.operand, allowed)
        if isinstance(node.op, pyast.USub):
            if isinstance(operand, Const):
                return Const(-operand.value)
            return Call("neg", (operand,))
        if isinstance(node.op, pyast.UAdd):
            return operand
    if isinstance(node, pyast.BinOp):
        left = _convert(node.left, allowed)
        if isinstance(node.op, pyast.Pow):
            if isinstance(node.right, pyast.Constant) and node.right.value in (2, 3):
                return Call("square" if node.right.value == 2 else "cube", (left,))
            raise ExpressionSyntaxError("only ** 2 and ** 3 are supported")
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise ExpressionSyntaxError(f"operator {type(node.op).__name__} is not allowed")
        return Call(op, (left, _convert(node.right, allowed)))
    if isinstance(node, pyast.Call) and isinstance(node.func, pyast.Name) and not node.keywords:
        name = node.func.id
        try:
            spec = get_operator(name)
        except KeyError as exc:
            raise ExpressionSyntaxError(f"function {name!r} is not an allowed operator") from exc
        if len(node.args) != spec.arity:
            raise ExpressionSyntaxError(f"{name} expects {spec.arity} arguments")
        return Call(name, tuple(_convert(a, allowed) for a in node.args))
    raise ExpressionSyntaxError(f"disallowed syntax: {pyast.dump(node)[:80]}")
