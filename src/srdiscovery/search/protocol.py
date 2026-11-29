"""Search contracts shared by native search and external adapters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..expressions.ast import Expr, from_dict
from ..expressions.operators import Grammar

COUPLING_MODES = ("native_fit", "in_search", "external_proposal", "rerank")
CANDIDATE_STATUSES = ("valid", "invalid_nonfinite", "invalid_domain", "unsupported_operator",
                      "diverged", "malformed_reply", "constraint_violation", "error")


#: Forms every explicit-map engine can serve because workflows reduce them to
#: explicit regression targets (derivatives, next steps, lagged inputs, PDE stencils).
REDUCIBLE_FORMS = ("explicit_map", "ode_rhs", "discrete_map", "delay", "pde_rhs")


@dataclass(frozen=True)
class SearchBudget:
    """Explicit budget types. ``None`` means unlimited for that type.

    Wall-time limits make results machine-dependent, so deterministic smoke
    runs use generation/evaluation caps only.
    """

    max_generations: int | None = 40
    population_size: int = 200
    max_evaluations: int | None = None
    max_seconds: float | None = None
    max_model_calls: int | None = None
    #: Early stop when the best objective improves by less than this relative
    #: amount over ``early_stop_patience`` generations (e.g. 0.001 / 3).
    early_stop_rel_improvement: float | None = None
    early_stop_patience: int = 3

    def to_dict(self) -> dict:
        return {
            "max_generations": self.max_generations,
            "population_size": self.population_size,
            "max_evaluations": self.max_evaluations,
            "max_seconds": self.max_seconds,
            "max_model_calls": self.max_model_calls,
            "early_stop_rel_improvement": self.early_stop_rel_improvement,
            "early_stop_patience": self.early_stop_patience,
        }

    def plateaued(self, best_history: list[float]) -> bool:
        """True when the early-stop rule fires for the per-generation best values."""
        tol, k = self.early_stop_rel_improvement, self.early_stop_patience
        if tol is None or len(best_history) <= k:
            return False
        old, new = best_history[-k - 1], best_history[-1]
        if not (np.isfinite(old) and np.isfinite(new)):
            return False
        return (old - new) <= tol * max(abs(old), 1e-300)

    @classmethod
    def from_dict(cls, d: Mapping | None) -> SearchBudget:
        if not d:
            return cls()
        known = {"max_generations", "population_size", "max_evaluations", "max_seconds",
                 "max_model_calls", "early_stop_rel_improvement", "early_stop_patience"}
        aliases = {"generations": "max_generations", "population": "population_size",
                   "per_search_seconds": "max_seconds", "evaluations": "max_evaluations"}
        out = {}
        for k, v in d.items():
            k = aliases.get(k, k)
            if k not in known:
                raise ValueError(f"unknown budget key {k!r}")
            out[k] = v
        return cls(**out)


@dataclass(frozen=True)
class BackendCapabilities:
    engine_id: str
    version: str
    equation_forms: tuple[str, ...] = ("explicit_map",)
    primitives: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    seed_control: bool = True
    budget_types: tuple[str, ...] = ("max_generations",)
    candidate_callback: bool = False
    coupling_modes: tuple[str, ...] = ("native_fit",)
    export_support: tuple[str, ...] = ("json",)
    optional_dependency: str | None = None

    def supports(self, mode: str) -> bool:
        return mode in self.coupling_modes

    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


@dataclass(frozen=True)
class SearchProblem:
    """What a search engine may see: training data, inner validation, the
    target definition, grammar and declared priors.

    Reference equations and outer-test labels are deliberately *not* fields
    here; they live in ``srdiscovery.evaluation.EvaluationContext``.
    An answer-disclosed research arm must set ``answer_disclosed=True``.
    """

    train: Mapping[str, np.ndarray]
    y_train: np.ndarray
    variables: tuple[str, ...]
    target: str
    validation: Mapping[str, np.ndarray] | None = None
    y_validation: np.ndarray | None = None
    grammar: Grammar = field(default_factory=Grammar)
    model_form: str = "explicit_map"
    units: Mapping[str, str] = field(default_factory=dict)
    priors: tuple[dict, ...] = ()
    answer_disclosed: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.y_train)
        for v in self.variables:
            if v not in self.train:
                raise ValueError(f"training view lacks variable {v!r}")
            if len(self.train[v]) != n:
                raise ValueError(f"training column {v!r} has wrong length")
        if (self.validation is None) != (self.y_validation is None):
            raise ValueError("validation inputs and targets must be given together")
        if not np.all(np.isfinite(self.y_train)):
            raise ValueError("training targets contain nonfinite values")


@dataclass(frozen=True)
class ScoringContext:
    """Inputs for a candidate evaluator call (one partition of one problem)."""

    bindings: Mapping[str, np.ndarray]
    y: np.ndarray
    partition: str
    grammar: Grammar
    problem: SearchProblem | None = None


@dataclass
class ScoreBreakdown:
    """Score of one candidate: lower ``total`` is better."""

    total: float
    status: str = "valid"
    terms: dict[str, float] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    resources: dict[str, float] = field(default_factory=dict)
    reason: str | None = None

    @property
    def valid(self) -> bool:
        return self.status == "valid" and bool(np.isfinite(self.total))

    def to_dict(self) -> dict:
        return {
            "total": _jsonable(self.total),
            "status": self.status,
            "terms": {k: _jsonable(v) for k, v in self.terms.items()},
            "flags": list(self.flags),
            "resources": dict(self.resources),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, d: Mapping) -> ScoreBreakdown:
        return cls(
            total=_unjson(d["total"]),
            status=d.get("status", "valid"),
            terms={k: _unjson(v) for k, v in d.get("terms", {}).items()},
            flags=list(d.get("flags", [])),
            resources=dict(d.get("resources", {})),
            reason=d.get("reason"),
        )


def _jsonable(v: float) -> float | str:
    v = float(v)
    if np.isfinite(v):
        return v
    return "nan" if np.isnan(v) else ("inf" if v > 0 else "-inf")


def _unjson(v) -> float:
    return float(v)


@runtime_checkable
class CandidateEvaluator(Protocol):
    """Custom candidate-level objective (expression tree -> score)."""

    def score(self, equation: Expr, context: ScoringContext) -> ScoreBreakdown: ...


@dataclass
class Candidate:
    expression: Expr
    train: ScoreBreakdown
    complexity: float
    validation: ScoreBreakdown | None = None
    raw: str | None = None
    generation: int | None = None
    origin: str = "search"

    @property
    def key(self) -> str:
        return self.expression.key()

    def to_dict(self) -> dict:
        return {
            "expression": self.expression.to_dict(),
            "infix": str(self.expression),
            "raw": self.raw if self.raw is not None else str(self.expression),
            "canonical": None,
            "complexity": self.complexity,
            "train": self.train.to_dict(),
            "validation": self.validation.to_dict() if self.validation else None,
            "generation": self.generation,
            "origin": self.origin,
        }

    @classmethod
    def from_dict(cls, d: Mapping) -> Candidate:
        return cls(
            expression=from_dict(d["expression"]),
            train=ScoreBreakdown.from_dict(d["train"]),
            complexity=float(d["complexity"]),
            validation=ScoreBreakdown.from_dict(d["validation"]) if d.get("validation") else None,
            raw=d.get("raw"),
            generation=d.get("generation"),
            origin=d.get("origin", "search"),
        )


@dataclass
class CandidateSet:
    candidates: list[Candidate]
    engine: str
    termination_reason: str
    budget: SearchBudget
    budget_used: dict[str, float] = field(default_factory=dict)
    coupling_mode: str = "native_fit"
    trace: list[dict] = field(default_factory=list)
    invalid_counts: dict[str, int] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.candidates)

    def summary(self) -> dict:
        return {
            "engine": self.engine,
            "coupling_mode": self.coupling_mode,
            "termination_reason": self.termination_reason,
            "budget": self.budget.to_dict(),
            "budget_used": dict(self.budget_used),
            "n_candidates": len(self.candidates),
            "invalid_counts": dict(self.invalid_counts),
        }


@runtime_checkable
class SearchEngine(Protocol):
    engine_id: str

    def capabilities(self) -> BackendCapabilities: ...

    def search(self, problem: SearchProblem, budget: SearchBudget, *, seed: int,
               evaluator: CandidateEvaluator | None = None) -> CandidateSet: ...
