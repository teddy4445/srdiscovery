"""Dimensional analysis over SI base dimensions.

Units are parsed from strings such as ``"N/m"``, ``"m/s^2"``, ``"kg*m/s^2"``
or ``"1"`` (dimensionless) into exponent vectors over (m, kg, s, A, K, mol,
cd). Expressions are checked with ``infer_units``:

* ``add``/``sub`` (and ``abs``/``neg``) require equal dimensions;
* ``mul``/``div``/``pdiv`` add/subtract exponents, ``square``/``cube``/
  ``sqrt``/``psqrt``/``pinv`` scale them;
* transcendental functions require dimensionless arguments.

Numeric constants follow a declared ``constant_policy``: ``"dimensionless"``
(strict) or ``"free"`` (a constant may carry whatever unit makes its
immediate context consistent; a product containing a free constant becomes
free). ``"unknown"`` variable units are free as well.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

from ..expressions.ast import Call, Const, Expr, Var

BASE = ("m", "kg", "s", "A", "K", "mol", "cd")
_DERIVED = {
    "N": {"kg": 1, "m": 1, "s": -2},
    "J": {"kg": 1, "m": 2, "s": -2},
    "W": {"kg": 1, "m": 2, "s": -3},
    "Pa": {"kg": 1, "m": -1, "s": -2},
    "Hz": {"s": -1},
    "C": {"A": 1, "s": 1},
    "V": {"kg": 1, "m": 2, "s": -3, "A": -1},
    "F": {"kg": -1, "m": -2, "s": 4, "A": 2},
    "Ohm": {"kg": 1, "m": 2, "s": -3, "A": -2},
    "g": {"kg": 1},  # scale factors are irrelevant for dimensions
    "cm": {"m": 1},
    "mm": {"m": 1},
    "km": {"m": 1},
    "min": {"s": 1},
    "h": {"s": 1},
    "rad": {},
    "sr": {},
    "1": {},
}


class UnitError(ValueError):
    pass


@dataclass(frozen=True)
class Dim:
    """Exponent vector; ``free=True`` means "any dimension" (wildcard)."""

    exps: tuple[Fraction, ...] = tuple(Fraction(0) for _ in BASE)
    free: bool = False

    @classmethod
    def wildcard(cls) -> Dim:
        return cls(free=True)

    @property
    def dimensionless(self) -> bool:
        return not self.free and all(e == 0 for e in self.exps)

    def __mul__(self, o: Dim) -> Dim:
        if self.free or o.free:
            return Dim.wildcard()
        return Dim(tuple(a + b for a, b in zip(self.exps, o.exps)))

    def __truediv__(self, o: Dim) -> Dim:
        if self.free or o.free:
            return Dim.wildcard()
        return Dim(tuple(a - b for a, b in zip(self.exps, o.exps)))

    def power(self, p: Fraction | int) -> Dim:
        if self.free:
            return self
        return Dim(tuple(e * Fraction(p) for e in self.exps))

    def compatible(self, o: Dim) -> bool:
        return self.free or o.free or self.exps == o.exps

    def __str__(self) -> str:
        if self.free:
            return "*"
        parts = [f"{b}^{e}" if e != 1 else b for b, e in zip(BASE, self.exps) if e != 0]
        return "*".join(parts) or "1"


_TOKEN = re.compile(r"([A-Za-z]+)(?:\^?(-?\d+(?:/\d+)?))?")


def parse_units(text: str | None) -> Dim:
    """Parse a unit string. ``None``/``"unknown"`` yields a wildcard."""
    if text is None or str(text).strip().lower() in ("unknown", "", "?"):
        return Dim.wildcard()
    s = str(text).replace(" ", "").replace("**", "^")
    if s in ("1", "dimensionless", "-"):
        return Dim()
    num, _, den = s.partition("/")
    out = Dim()
    for part, sign in ((num, 1), (den, -1)):
        if not part:
            continue
        for factor in part.replace("(", "").replace(")", "").split("*"):
            if factor in ("", "1"):
                continue
            m = _TOKEN.fullmatch(factor)
            if not m:
                raise UnitError(f"cannot parse unit factor {factor!r} in {text!r}")
            sym, exp = m.group(1), Fraction(m.group(2) or 1)
            if sym in BASE:
                base = {sym: 1}
            elif sym in _DERIVED:
                base = _DERIVED[sym]
            else:
                raise UnitError(f"unknown unit symbol {sym!r} in {text!r}")
            vec = tuple(Fraction(base.get(b, 0)) * exp * sign for b in BASE)
            out = out * Dim(vec)
    return out


@dataclass(frozen=True)
class UnitCheck:
    consistent: bool
    dim: Dim
    violations: tuple[str, ...] = ()
    matches_target: bool | None = None

    def to_dict(self) -> dict:
        return {"consistent": self.consistent, "unit": str(self.dim),
                "violations": list(self.violations), "matches_target": self.matches_target}


def infer_units(expr: Expr, units: Mapping[str, str | None], *,
                constant_policy: str = "free", target: str | None = None) -> UnitCheck:
    """Infer the dimension of ``expr`` and collect consistency violations."""
    if constant_policy not in ("free", "dimensionless"):
        raise ValueError("constant_policy must be 'free' or 'dimensionless'")
    violations: list[str] = []
    parsed = {k: parse_units(v) for k, v in units.items()}

    def rec(node: Expr) -> Dim:
        if isinstance(node, Var):
            return parsed.get(node.name, Dim.wildcard())
        if isinstance(node, Const):
            return Dim.wildcard() if constant_policy == "free" else Dim()
        assert isinstance(node, Call)
        a = [rec(x) for x in node.args]
        op = node.op
        if op in ("add", "sub"):
            if not a[0].compatible(a[1]):
                violations.append(f"{op}: {a[0]} vs {a[1]} in {node}")
                return a[0] if not a[0].free else a[1]
            return a[1] if a[0].free else a[0]
        if op == "mul":
            return a[0] * a[1]
        if op in ("div", "pdiv"):
            return a[0] / a[1]
        if op in ("neg", "abs"):
            return a[0]
        if op == "square":
            return a[0].power(2)
        if op == "cube":
            return a[0].power(3)
        if op in ("sqrt", "psqrt"):
            return a[0].power(Fraction(1, 2))
        if op == "pinv":
            return a[0].power(-1)
        # transcendental / everything else: argument must be dimensionless
        for x in a:
            if not (x.free or x.dimensionless):
                violations.append(f"{op} of dimensional argument [{x}] in {node}")
        return Dim()

    dim = rec(expr)
    match = None
    if target is not None:
        match = dim.compatible(parsed.get(target, Dim.wildcard()))
        if not match:
            violations.append(f"result [{dim}] does not match target [{parsed.get(target)}]")
    return UnitCheck(not violations, dim, tuple(violations), match)
