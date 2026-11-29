"""Typed, immutable expression trees.

Three node types exist: ``Var`` (a bound variable), ``Const`` (a
numeric coefficient, optionally carrying a stable coefficient ID) and
``Call`` (an operator from the registry applied to child nodes).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from .operators import Grammar, get_operator

AST_VERSION = 1


class Expr:
    """Base class for expression nodes."""

    __slots__ = ()

    # -- structure ---------------------------------------------------------
    def children(self) -> tuple[Expr, ...]:
        return ()

    def size(self) -> int:
        return 1 + sum(c.size() for c in self.children())

    def depth(self) -> int:
        kids = self.children()
        return 1 + (max(c.depth() for c in kids) if kids else 0)

    def walk(self) -> Iterator[Expr]:
        yield self
        for c in self.children():
            yield from c.walk()

    def variables(self) -> list[str]:
        seen: dict[str, None] = {}
        for node in self.walk():
            if isinstance(node, Var):
                seen.setdefault(node.name, None)
        return list(seen)

    def constants(self) -> list[Const]:
        return [n for n in self.walk() if isinstance(n, Const)]

    def operators(self) -> list[str]:
        return [n.op for n in self.walk() if isinstance(n, Call)]

    def complexity(self, grammar: Grammar | None = None) -> float:
        """Stable weighted complexity: leaves cost 1, operators their declared cost."""
        total = 0.0
        for node in self.walk():
            if isinstance(node, Call):
                total += grammar.cost(node.op) if grammar else get_operator(node.op).complexity
            else:
                total += 1.0
        return round(total, 6)

    # -- path based editing (used by genetic operators) --------------------
    def paths(self) -> list[tuple[int, ...]]:
        out: list[tuple[int, ...]] = []

        def rec(node: Expr, path: tuple[int, ...]) -> None:
            out.append(path)
            for i, c in enumerate(node.children()):
                rec(c, path + (i,))

        rec(self, ())
        return out

    def get(self, path: tuple[int, ...]) -> Expr:
        node: Expr = self
        for i in path:
            node = node.children()[i]
        return node

    def replace(self, path: tuple[int, ...], new: Expr) -> Expr:
        if not path:
            return new
        assert isinstance(self, Call)
        i = path[0]
        args = list(self.args)
        args[i] = args[i].replace(path[1:], new)
        return Call(self.op, tuple(args))

    # -- serialization -------------------------------------------------------
    def to_dict(self) -> dict:
        raise NotImplementedError

    def key(self) -> str:
        """Literal structural key (operator IDs and full-precision constants)."""
        raise NotImplementedError

    def __str__(self) -> str:
        return to_infix(self)


@dataclass(frozen=True, slots=True)
class Var(Expr):
    name: str

    def to_dict(self) -> dict:
        return {"type": "var", "name": self.name}

    def key(self) -> str:
        return self.name


@dataclass(frozen=True, slots=True)
class Const(Expr):
    value: float
    id: str | None = None

    def to_dict(self) -> dict:
        d: dict = {"type": "const", "value": float(self.value)}
        if self.id is not None:
            d["id"] = self.id
        return d

    def key(self) -> str:
        return repr(float(self.value))


@dataclass(frozen=True, slots=True)
class Call(Expr):
    op: str
    args: tuple[Expr, ...]

    def __post_init__(self) -> None:
        spec = get_operator(self.op)
        if len(self.args) != spec.arity:
            raise ValueError(f"{self.op} expects {spec.arity} args, got {len(self.args)}")

    def children(self) -> tuple[Expr, ...]:
        return self.args

    def to_dict(self) -> dict:
        return {"type": "call", "op": self.op, "args": [a.to_dict() for a in self.args]}

    def key(self) -> str:
        return f"{self.op}(" + ",".join(a.key() for a in self.args) + ")"


def from_dict(data: dict) -> Expr:
    kind = data.get("type")
    if kind == "var":
        return Var(str(data["name"]))
    if kind == "const":
        return Const(float(data["value"]), data.get("id"))
    if kind == "call":
        return Call(str(data["op"]), tuple(from_dict(a) for a in data["args"]))
    raise ValueError(f"unknown expression node type {kind!r}")


def assign_constant_ids(expr: Expr, prefix: str = "c") -> Expr:
    """Return a copy whose constants carry IDs ``c0, c1, ...`` in pre-order."""
    counter = iter(range(10**9))

    def rec(node: Expr) -> Expr:
        if isinstance(node, Const):
            return Const(node.value, f"{prefix}{next(counter)}")
        if isinstance(node, Call):
            return Call(node.op, tuple(rec(a) for a in node.args))
        return node

    return rec(expr)


def set_constants(expr: Expr, values: list[float]) -> Expr:
    """Replace constants in pre-order with ``values`` (IDs are preserved)."""
    it = iter(values)

    def rec(node: Expr) -> Expr:
        if isinstance(node, Const):
            return Const(float(next(it)), node.id)
        if isinstance(node, Call):
            return Call(node.op, tuple(rec(a) for a in node.args))
        return node

    out = rec(expr)
    return out


def _fmt_const(v: float) -> str:
    if v == int(v) and abs(v) < 1e6:
        return str(int(v)) if v >= 0 else f"({int(v)})"
    s = f"{v:.6g}"
    return f"({s})" if v < 0 else s


def to_infix(expr: Expr) -> str:
    """Human-readable infix string that ``srdiscovery.expressions.parse`` accepts."""
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, Const):
        return _fmt_const(expr.value)
    assert isinstance(expr, Call)
    spec = get_operator(expr.op)
    args = [to_infix(a) for a in expr.args]
    if spec.infix:
        return f"({args[0]} {spec.infix} {args[1]})"
    if expr.op == "neg":
        return f"(-{args[0]})"
    return f"{expr.op}(" + ", ".join(args) + ")"
