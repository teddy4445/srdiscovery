"""Symbolic layer + linear head (activation distillation student)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..expressions.ast import Call, Const, Expr
from ..expressions.models import MODEL_SCHEMA_VERSION, EquationModel, _as_bindings


@dataclass(frozen=True)
class LinearHead:
    weights: np.ndarray
    bias: float
    fit_info: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, H: np.ndarray, y: np.ndarray, *, method: str = "least_squares", seed: int = 0,
            lr: float = 0.01, epochs: int = 100, batch_size: int = 32) -> LinearHead:
        """Fit only the head; the symbolic layer outputs ``H`` are fixed inputs."""
        H, y = np.asarray(H, float), np.asarray(y, float)
        if method == "least_squares":
            A = np.column_stack([H, np.ones(len(H))])
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            return cls(coef[:-1], float(coef[-1]), {"method": method, "n_rows": len(y)})
        if method == "sgd":
            rng = np.random.default_rng(seed)
            mu, sd = H.mean(0), np.where(H.std(0) > 0, H.std(0), 1.0)
            Z = (H - mu) / sd
            w, b = np.zeros(H.shape[1]), float(y.mean())
            for _ in range(epochs):
                perm = rng.permutation(len(y))
                for s in range(0, len(y), batch_size):
                    i = perm[s:s + batch_size]
                    e = Z[i] @ w + b - y[i]
                    w -= lr * 2 * Z[i].T @ e / len(i)
                    b -= lr * 2 * float(e.mean())
            return cls(w / sd, float(b - (w / sd) @ mu),
                       {"method": method, "lr": lr, "epochs": epochs, "n_rows": len(y)})
        raise ValueError("head method must be 'least_squares' or 'sgd'")

    def __call__(self, H: np.ndarray) -> np.ndarray:
        return np.asarray(H, float) @ self.weights + self.bias

    def to_dict(self) -> dict:
        return {"weights": self.weights.tolist(), "bias": self.bias, "fit_info": self.fit_info}

    @classmethod
    def from_dict(cls, d: Mapping) -> LinearHead:
        return cls(np.asarray(d["weights"], float), float(d["bias"]), dict(d.get("fit_info", {})))


@dataclass(frozen=True)
class SymbolicLayerModel:
    """``y = head(f_1(x), ..., f_n(x))`` with one symbolic equation per neuron."""

    equations: tuple[EquationModel, ...]
    target: str
    variables: tuple[str, ...]
    head: LinearHead
    metadata: dict[str, Any] = field(default_factory=dict)
    model_form: str = "explicit_map"

    def layer_outputs(self, inputs: Any) -> np.ndarray:
        b = _as_bindings(inputs, self.variables)
        return np.column_stack([eq.evaluate(b) for eq in self.equations])

    def evaluate(self, inputs: Any) -> np.ndarray:
        return self.head(self.layer_outputs(inputs))

    predict = evaluate

    def complexity(self) -> float:
        """Whole-model complexity: sum of neuron equations plus one per head term."""
        return round(sum(e.complexity() for e in self.equations) + len(self.equations) + 1, 6)

    def composed(self) -> Expr:
        out: Expr = Const(self.head.bias)
        for w, eq in zip(self.head.weights, self.equations):
            out = Call("add", (out, Call("mul", (Const(float(w)), eq.expression))))
        return out

    def equations_fingerprint(self) -> str:
        return hashlib.sha256(json.dumps([e.to_dict()["expression"] for e in self.equations],
                                         sort_keys=True).encode()).hexdigest()

    def __str__(self) -> str:
        return (f"{self.target} = head({len(self.equations)} symbolic neurons); "
                + "; ".join(f"h{i} = {e.expression}" for i, e in enumerate(self.equations)))

    def to_latex(self) -> str:
        rows = [f"h_{{{i}}} = " + e.to_latex().split(" = ", 1)[1] for i, e in enumerate(self.equations)]
        head = " + ".join(f"{w:.4g} h_{{{i}}}" for i, w in enumerate(self.head.weights))
        return "\\begin{aligned}\n" + " \\\\\n".join(rows) + \
            f" \\\\\n{self.target} &= {head} + {self.head.bias:.4g}\n\\end{{aligned}}"

    def to_dict(self) -> dict:
        return {"kind": "symbolic_layer_model", "schema_version": MODEL_SCHEMA_VERSION,
                "target": self.target, "variables": list(self.variables),
                "equations": [e.to_dict() for e in self.equations], "head": self.head.to_dict(),
                "complexity": self.complexity(), "latex": self.to_latex(),
                "equations_fingerprint": self.equations_fingerprint(),
                "metadata": dict(self.metadata)}

    @classmethod
    def from_dict(cls, d: Mapping) -> SymbolicLayerModel:
        return cls(tuple(EquationModel.from_dict(e) for e in d["equations"]), d["target"],
                   tuple(d["variables"]), LinearHead.from_dict(d["head"]),
                   dict(d.get("metadata", {})))
