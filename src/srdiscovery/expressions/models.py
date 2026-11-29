"""Portable equation models (scalar maps and vector equation systems)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .ast import AST_VERSION, Const, Expr, assign_constant_ids, from_dict, set_constants
from .evaluate import evaluate
from .export import to_latex, to_python_source
from .operators import PROTECT_EPS

MODEL_SCHEMA_VERSION = 1

MODEL_FORMS = (
    "explicit_map",  # y = f(x)
    "ode_rhs",  # dx/dt = f(x, t, u)
    "pde_rhs",
    "integral_law",
    "delay",
    "discrete_map",  # x[k+1] = f(x[k])
    "residual_closure",
)


def _as_bindings(inputs: Any, variables: tuple[str, ...]) -> dict[str, np.ndarray]:
    if isinstance(inputs, Mapping):
        return {v: np.asarray(inputs[v], dtype=float) for v in variables}
    if hasattr(inputs, "column_names"):  # pyarrow.Table
        return {v: np.asarray(inputs.column(v).to_numpy(), dtype=float) for v in variables}
    arr = np.asarray(inputs, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[1] != len(variables):
        raise ValueError(f"expected {len(variables)} input columns {variables}, got {arr.shape[1]}")
    return {v: arr[:, i] for i, v in enumerate(variables)}


@dataclass(frozen=True)
class EquationModel:
    """A versioned, portable equation ``target = expression(variables)``.

    ``variables`` is the ordered input binding used when ``evaluate`` receives
    a 2-D array. Coefficients carry stable IDs (``c0``, ``c1``...), and
    ``parameters`` maps those IDs to fitted values.
    """

    expression: Expr
    target: str
    variables: tuple[str, ...]
    model_form: str = "explicit_map"
    units: dict[str, str | None] = field(default_factory=dict)
    domain: dict[str, tuple[float, float]] = field(default_factory=dict)
    conventions: dict[str, Any] = field(
        default_factory=lambda: {"protect_eps": PROTECT_EPS, "dtype": "float64"}
    )
    transform: dict | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.model_form not in MODEL_FORMS:
            raise ValueError(f"unknown model_form {self.model_form!r}")
        missing = set(self.expression.variables()) - set(self.variables)
        if missing:
            raise ValueError(f"expression uses unbound variables {sorted(missing)}")
        if any(c.id is None for c in self.expression.constants()):
            object.__setattr__(self, "expression", assign_constant_ids(self.expression))

    # -- convenience ---------------------------------------------------------
    @property
    def parameters(self) -> dict[str, float]:
        return {c.id: float(c.value) for c in self.expression.constants() if c.id}

    def with_parameters(self, values: Mapping[str, float] | list[float]) -> EquationModel:
        if isinstance(values, Mapping):
            consts = self.expression.constants()
            ordered = [values.get(c.id, c.value) if c.id else c.value for c in consts]
        else:
            ordered = list(values)
        return replace(self, expression=set_constants(self.expression, ordered))

    def complexity(self) -> float:
        return self.expression.complexity()

    def evaluate(self, inputs: Any) -> np.ndarray:
        return evaluate(self.expression, _as_bindings(inputs, self.variables))

    predict = evaluate

    def __str__(self) -> str:
        return f"{self.target} = {self.expression}"

    def to_latex(self, symbols: Mapping[str, str] | None = None) -> str:
        lhs = self.target
        if self.model_form == "ode_rhs":
            lhs = f"\\frac{{d {self.target}}}{{dt}}"
        return f"{lhs} = {to_latex(self.expression, symbols)}"

    def to_python(self) -> str:
        return to_python_source(self.expression)

    def to_sympy(self):
        from .export import to_sympy

        return to_sympy(self.expression)

    # -- serialization -------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "kind": "equation_model",
            "schema_version": MODEL_SCHEMA_VERSION,
            "ast_version": AST_VERSION,
            "target": self.target,
            "variables": list(self.variables),
            "model_form": self.model_form,
            "expression": self.expression.to_dict(),
            "infix": str(self.expression),
            "latex": self.to_latex(),
            "parameters": self.parameters,
            "complexity": self.complexity(),
            "units": dict(self.units),
            "domain": {k: list(v) for k, v in self.domain.items()},
            "conventions": dict(self.conventions),
            "transform": self.transform,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EquationModel:
        if data.get("kind", "equation_model") != "equation_model":
            raise ValueError("not an equation_model record")
        if int(data.get("schema_version", 1)) > MODEL_SCHEMA_VERSION:
            raise ValueError("equation model was written by a newer schema version")
        return cls(
            expression=from_dict(data["expression"]),
            target=data["target"],
            variables=tuple(data["variables"]),
            model_form=data.get("model_form", "explicit_map"),
            units=dict(data.get("units", {})),
            domain={k: (float(v[0]), float(v[1])) for k, v in data.get("domain", {}).items()},
            conventions=dict(data.get("conventions", {})),
            transform=data.get("transform"),
            metadata=dict(data.get("metadata", {})),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


@dataclass(frozen=True)
class EquationSystem:
    """A vector equation system, e.g. an ODE right-hand side ``dx/dt = f(x)``.

    ``states`` fixes the state ordering for solvers; ``equations`` maps each
    state to the ``EquationModel`` for its time derivative.
    """

    states: tuple[str, ...]
    equations: dict[str, EquationModel]
    model_form: str = "ode_rhs"
    time_variable: str = "t"
    exogenous: tuple[str, ...] = ()
    units: dict[str, str | None] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if set(self.states) != set(self.equations):
            raise ValueError("equations must be given for exactly the declared states")
        allowed = set(self.states) | {self.time_variable} | set(self.exogenous)
        for s, eq in self.equations.items():
            extra = set(eq.expression.variables()) - allowed
            if extra:
                raise ValueError(f"equation for {s!r} uses undeclared variables {sorted(extra)}")

    @property
    def variables(self) -> tuple[str, ...]:
        return tuple(self.states) + (self.time_variable,) + tuple(self.exogenous)

    def rhs(self, t: float, y: np.ndarray, exogenous: Mapping[str, float] | None = None) -> np.ndarray:
        b = {s: np.atleast_1d(float(v)) for s, v in zip(self.states, y)}
        b[self.time_variable] = np.atleast_1d(float(t))
        for k, v in (exogenous or {}).items():
            b[k] = np.atleast_1d(float(v))
        return np.array([float(evaluate(self.equations[s].expression, b)[0]) for s in self.states])

    def evaluate(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {s: evaluate(self.equations[s].expression, inputs) for s in self.states}

    def complexity(self) -> float:
        return round(sum(e.complexity() for e in self.equations.values()), 6)

    def to_latex(self) -> str:
        rows = [self.equations[s].to_latex() for s in self.states]
        return "\\begin{aligned}\n" + " \\\\\n".join(r.replace(" = ", " &= ", 1) for r in rows) + "\n\\end{aligned}"

    def __str__(self) -> str:
        if self.model_form == "discrete_map":
            return "; ".join(f"{s}[k+1] = {self.equations[s].expression}" for s in self.states)
        return "; ".join(f"d{s}/d{self.time_variable} = {self.equations[s].expression}" for s in self.states)

    def to_dict(self) -> dict:
        return {
            "kind": "equation_system",
            "schema_version": MODEL_SCHEMA_VERSION,
            "model_form": self.model_form,
            "states": list(self.states),
            "time_variable": self.time_variable,
            "exogenous": list(self.exogenous),
            "units": dict(self.units),
            "equations": {s: self.equations[s].to_dict() for s in self.states},
            "latex": self.to_latex(),
            "complexity": self.complexity(),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EquationSystem:
        if data.get("kind") != "equation_system":
            raise ValueError("not an equation_system record")
        return cls(
            states=tuple(data["states"]),
            equations={s: EquationModel.from_dict(e) for s, e in data["equations"].items()},
            model_form=data.get("model_form", "ode_rhs"),
            time_variable=data.get("time_variable", "t"),
            exogenous=tuple(data.get("exogenous", ())),
            units=dict(data.get("units", {})),
            metadata=dict(data.get("metadata", {})),
        )


def load_model(data: Mapping[str, Any]):
    if data.get("kind") == "equation_system":
        return EquationSystem.from_dict(data)
    if data.get("kind") == "symbolic_layer_model":
        from ..distillation.models import SymbolicLayerModel

        return SymbolicLayerModel.from_dict(data)
    return EquationModel.from_dict(data)


__all__ = ["EquationModel", "EquationSystem", "MODEL_FORMS", "load_model", "Const"]
