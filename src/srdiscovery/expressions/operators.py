"""Operator registry with explicit numerical semantics.

Every operator declares its arity, evaluation domain, complexity cost, an
optional units rule, and printing rules for LaTeX/SymPy/Python. Protected
operators have *explicit* definitions (documented below) and keep a distinct
registry ID from their unprotected counterparts, so ``div`` and ``pdiv`` are
never considered equal merely because their printed forms look alike.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

#: Threshold used by protected operators.
PROTECT_EPS = 1e-10
#: Exponent clip used by the protected exponential.
EXP_CLIP = 50.0


def _pdiv(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Protected division: ``a / b`` where ``|b| > eps``, otherwise ``1.0``."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    out = np.ones_like(a, dtype=float)
    ok = np.abs(b) > PROTECT_EPS
    np.divide(a, b, out=out, where=ok)
    return out


def _plog(a: np.ndarray) -> np.ndarray:
    """Protected log: ``log(|a|)`` where ``|a| > eps``, otherwise ``0.0``."""
    a = np.asarray(a, dtype=float)
    out = np.zeros_like(a, dtype=float)
    ok = np.abs(a) > PROTECT_EPS
    np.log(np.abs(a), out=out, where=ok)
    return out


def _psqrt(a: np.ndarray) -> np.ndarray:
    """Protected square root: ``sqrt(|a|)``."""
    return np.sqrt(np.abs(np.asarray(a, dtype=float)))


def _pexp(a: np.ndarray) -> np.ndarray:
    """Protected exponential: ``exp(clip(a, -50, 50))``."""
    return np.exp(np.clip(np.asarray(a, dtype=float), -EXP_CLIP, EXP_CLIP))


def _pinv(a: np.ndarray) -> np.ndarray:
    """Protected reciprocal: ``1 / a`` where ``|a| > eps``, otherwise ``1.0``."""
    return _pdiv(np.ones_like(np.asarray(a, dtype=float)), a)


#: Threshold used by gplearn's protected functions (gplearn.functions, v0.4.x).
GPLEARN_EPS = 0.001


def _gp_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """gplearn protected division: ``a / b`` where ``|b| > 0.001``, otherwise ``1.0``."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    out = np.ones_like(a, dtype=float)
    ok = np.abs(b) > GPLEARN_EPS
    np.divide(a, b, out=out, where=ok)
    return out


def _gp_log(a: np.ndarray) -> np.ndarray:
    """gplearn protected log: ``log(|a|)`` where ``|a| > 0.001``, otherwise ``0.0``."""
    a = np.asarray(a, dtype=float)
    out = np.zeros_like(a, dtype=float)
    ok = np.abs(a) > GPLEARN_EPS
    np.log(np.abs(a), out=out, where=ok)
    return out


def _gp_inv(a: np.ndarray) -> np.ndarray:
    """gplearn protected inverse: ``1 / a`` where ``|a| > 0.001``, otherwise ``0.0``."""
    a = np.asarray(a, dtype=float)
    out = np.zeros_like(a, dtype=float)
    ok = np.abs(a) > GPLEARN_EPS
    np.divide(1.0, a, out=out, where=ok)
    return out


def _units_same(*units: str | None) -> str | None:
    """Units rule for +/-: all operands must share units (or be unknown)."""
    known = {u for u in units if u is not None}
    if len(known) > 1:
        raise ValueError(f"incompatible units {sorted(known)}")
    return known.pop() if known else None


def _units_dimensionless(*units: str | None) -> str | None:
    for u in units:
        if u not in (None, "1", ""):
            raise ValueError(f"argument must be dimensionless, got {u!r}")
    return "1"


@dataclass(frozen=True)
class OperatorSpec:
    """Declarative definition of an operator.

    ``domain`` is ``"real"`` when the operator is total over finite reals,
    ``"protected"`` when it is total because of an explicit protection rule,
    and ``"restricted"`` when some finite inputs are invalid (returns NaN/inf;
    the evaluator then marks the candidate invalid).
    """

    name: str
    arity: int
    fn: Callable[..., np.ndarray]
    complexity: float = 1.0
    domain: str = "real"
    latex: str = ""
    python: str = ""
    sympy: str | None = None
    units_rule: Callable[..., str | None] | None = None
    infix: str | None = None
    doc: str = ""

    def __call__(self, *args: np.ndarray) -> np.ndarray:
        return self.fn(*args)


_REGISTRY: dict[str, OperatorSpec] = {}


def register_operator(spec: OperatorSpec, *, overwrite: bool = False) -> OperatorSpec:
    if spec.name in _REGISTRY and not overwrite:
        raise KeyError(f"operator {spec.name!r} already registered")
    _REGISTRY[spec.name] = spec
    return spec


def get_operator(name: str) -> OperatorSpec:
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"unknown operator {name!r}; known: {sorted(_REGISTRY)}") from exc


def operator_names() -> list[str]:
    return sorted(_REGISTRY)


for _spec in [
    OperatorSpec("add", 2, np.add, 1.0, latex="{0} + {1}", python="({0} + {1})", sympy="Add",
                 units_rule=_units_same, infix="+"),
    OperatorSpec("sub", 2, np.subtract, 1.0, latex="{0} - {1}", python="({0} - {1})",
                 sympy="Sub", units_rule=_units_same, infix="-"),
    OperatorSpec("mul", 2, np.multiply, 1.0, latex="{0} {1}", python="({0} * {1})", sympy="Mul",
                 infix="*"),
    OperatorSpec("div", 2, np.divide, 1.5, domain="restricted", latex="\\frac{{{0}}}{{{1}}}",
                 python="({0} / {1})", sympy="Div", infix="/",
                 doc="Ordinary division; zero denominators make the candidate invalid."),
    OperatorSpec("pdiv", 2, _pdiv, 1.5, domain="protected",
                 latex="\\operatorname{{pdiv}}\\left({0}, {1}\\right)", python="pdiv({0}, {1})",
                 sympy="pdiv", doc=_pdiv.__doc__ or ""),
    OperatorSpec("neg", 1, np.negative, 0.5, latex="-\\left({0}\\right)", python="(-{0})",
                 sympy="Neg", units_rule=lambda u: u),
    OperatorSpec("square", 1, np.square, 1.5, latex="\\left({0}\\right)^{{2}}",
                 python="({0} ** 2)", sympy="square"),
    OperatorSpec("cube", 1, lambda a: np.power(a, 3), 2.0, latex="\\left({0}\\right)^{{3}}",
                 python="({0} ** 3)", sympy="cube"),
    OperatorSpec("sin", 1, np.sin, 2.0, latex="\\sin\\left({0}\\right)", python="np.sin({0})",
                 sympy="sin", units_rule=_units_dimensionless),
    OperatorSpec("cos", 1, np.cos, 2.0, latex="\\cos\\left({0}\\right)", python="np.cos({0})",
                 sympy="cos", units_rule=_units_dimensionless),
    OperatorSpec("tanh", 1, np.tanh, 2.0, latex="\\tanh\\left({0}\\right)",
                 python="np.tanh({0})", sympy="tanh", units_rule=_units_dimensionless),
    OperatorSpec("exp", 1, np.exp, 2.5, domain="restricted", latex="e^{{{0}}}",
                 python="np.exp({0})", sympy="exp", units_rule=_units_dimensionless),
    OperatorSpec("pexp", 1, _pexp, 2.5, domain="protected",
                 latex="\\operatorname{{pexp}}\\left({0}\\right)", python="pexp({0})",
                 sympy="pexp", units_rule=_units_dimensionless, doc=_pexp.__doc__ or ""),
    OperatorSpec("log", 1, np.log, 2.5, domain="restricted", latex="\\log\\left({0}\\right)",
                 python="np.log({0})", sympy="log", units_rule=_units_dimensionless),
    OperatorSpec("plog", 1, _plog, 2.5, domain="protected",
                 latex="\\operatorname{{plog}}\\left({0}\\right)", python="plog({0})",
                 sympy="plog", units_rule=_units_dimensionless, doc=_plog.__doc__ or ""),
    OperatorSpec("sqrt", 1, np.sqrt, 2.0, domain="restricted", latex="\\sqrt{{{0}}}",
                 python="np.sqrt({0})", sympy="sqrt"),
    OperatorSpec("psqrt", 1, _psqrt, 2.0, domain="protected",
                 latex="\\sqrt{{\\left|{0}\\right|}}", python="psqrt({0})", sympy="psqrt",
                 doc=_psqrt.__doc__ or ""),
    OperatorSpec("pinv", 1, _pinv, 1.5, domain="protected",
                 latex="\\operatorname{{pinv}}\\left({0}\\right)", python="pinv({0})",
                 sympy="pinv", doc=_pinv.__doc__ or ""),
    OperatorSpec("abs", 1, np.abs, 1.5, latex="\\left|{0}\\right|", python="np.abs({0})",
                 sympy="Abs", units_rule=lambda u: u),
    OperatorSpec("tan", 1, np.tan, 2.5, domain="restricted", latex="\\tan\\left({0}\\right)",
                 python="np.tan({0})", sympy="tan", units_rule=_units_dimensionless),
    OperatorSpec("max", 2, np.maximum, 1.5, latex="\\max\\left({0}, {1}\\right)",
                 python="np.maximum({0}, {1})", sympy="Max", units_rule=_units_same),
    OperatorSpec("min", 2, np.minimum, 1.5, latex="\\min\\left({0}, {1}\\right)",
                 python="np.minimum({0}, {1})", sympy="Min", units_rule=_units_same),
    # gplearn-specific protected operators (threshold 0.001). Distinct IDs from pdiv/plog/pinv.
    OperatorSpec("gp_div", 2, _gp_div, 1.5, domain="protected",
                 latex="\\operatorname{{div}}_{{gp}}\\left({0}, {1}\\right)",
                 python="gp_div({0}, {1})", sympy="gp_div", doc=_gp_div.__doc__ or ""),
    OperatorSpec("gp_log", 1, _gp_log, 2.5, domain="protected",
                 latex="\\operatorname{{log}}_{{gp}}\\left({0}\\right)", python="gp_log({0})",
                 sympy="gp_log", units_rule=_units_dimensionless, doc=_gp_log.__doc__ or ""),
    OperatorSpec("gp_inv", 1, _gp_inv, 1.5, domain="protected",
                 latex="\\operatorname{{inv}}_{{gp}}\\left({0}\\right)", python="gp_inv({0})",
                 sympy="gp_inv", doc=_gp_inv.__doc__ or ""),
]:
    register_operator(_spec)


#: Numpy implementations of protected helpers, used by exported Python code.
PROTECTED_HELPERS: dict[str, Callable[..., np.ndarray]] = {
    "pdiv": _pdiv,
    "plog": _plog,
    "psqrt": _psqrt,
    "pexp": _pexp,
    "pinv": _pinv,
    "gp_div": _gp_div,
    "gp_log": _gp_log,
    "gp_inv": _gp_inv,
}


@dataclass(frozen=True)
class Grammar:
    """Configurable search grammar.

    ``operators`` maps operator IDs to sampling weights. ``terminal_weights``
    maps variable names to sampling weights (unlisted variables get weight 1).
    ``complexity_overrides`` lets a study change operator costs.
    """

    operators: dict[str, float] = field(
        default_factory=lambda: {"add": 1.0, "sub": 1.0, "mul": 1.0, "pdiv": 0.5}
    )
    terminal_weights: dict[str, float] = field(default_factory=dict)
    constant_probability: float = 0.25
    constant_range: tuple[float, float] = (-2.0, 2.0)
    max_depth: int = 5
    max_size: int = 25
    complexity_overrides: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, weight in self.operators.items():
            get_operator(name)
            if weight < 0:
                raise ValueError(f"operator weight for {name!r} must be >= 0")
        if self.max_depth < 1 or self.max_size < 1:
            raise ValueError("max_depth and max_size must be >= 1")
        if not 0.0 <= self.constant_probability <= 1.0:
            raise ValueError("constant_probability must be in [0, 1]")

    def cost(self, op_name: str) -> float:
        if op_name in self.complexity_overrides:
            return float(self.complexity_overrides[op_name])
        return get_operator(op_name).complexity

    def to_dict(self) -> dict:
        return {
            "operators": dict(self.operators),
            "terminal_weights": dict(self.terminal_weights),
            "constant_probability": self.constant_probability,
            "constant_range": list(self.constant_range),
            "max_depth": self.max_depth,
            "max_size": self.max_size,
            "complexity_overrides": dict(self.complexity_overrides),
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> Grammar:
        if not data:
            return cls()
        data = dict(data)
        ops = data.pop("operators", None)
        if isinstance(ops, list):
            ops = {name: 1.0 for name in ops}
        if "constant_range" in data:
            data["constant_range"] = tuple(data["constant_range"])
        unknown = set(data) - {
            "terminal_weights", "constant_probability", "constant_range", "max_depth",
            "max_size", "complexity_overrides",
        }
        if unknown:
            raise ValueError(f"unknown grammar keys: {sorted(unknown)}")
        if ops is not None:
            data["operators"] = {str(k): float(v) for k, v in ops.items()}
        return cls(**data)
