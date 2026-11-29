"""Scientist priors applied inside search, as objective wrappers.

``UnitPriorObjective`` checks every candidate's dimensions (``infer_units``) during
search, not after it:

* ``mode="hard"`` - inconsistent or wrong-dimension candidates are invalid
  (status ``constraint_violation``) and never reach selection;
* ``mode="soft"`` - they pay ``weight`` (added to the total; the ``unit_penalty`` term
  is recorded so reports can separate it from the error).

The prior is an explicit study input: its source (``declared`` by a scientist, or
``misleading`` in prior-audit suites) is stored with the trial.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from ..expressions.ast import Expr
from ..search.objectives import ErrorComplexityObjective
from ..search.protocol import ScoreBreakdown, ScoringContext
from .units import infer_units

MODES = ("hard", "soft")
#: ``dimensionless``: every constant is dimensionless (most informative);
#: ``scale``: as dimensionless, except one root-level multiplicative constant that may
#: carry units (laws with a dimensioned physical constant, e.g. Stefan-Boltzmann sigma);
#: ``free``: constants take any dimension (only catches adding incompatible units).
CONSTANT_POLICIES = ("dimensionless", "scale", "free")


def _strip_scale(e: Expr) -> Expr:
    """Remove a root ``c * f`` / ``f * c`` / ``-(c * f)`` scale constant, if present."""
    from ..expressions.ast import Call, Const

    if isinstance(e, Call) and e.op == "neg":
        inner = _strip_scale(e.args[0])
        return inner if inner is not e.args[0] else e
    if isinstance(e, Call) and e.op == "mul":
        a, b = e.args
        if isinstance(a, Const):
            return b
        if isinstance(b, Const):
            return a
    return e


@dataclass
class UnitPriorObjective:
    units: dict[str, str]
    target: str
    mode: str = "soft"
    weight: float = 0.5
    inner: object = field(default_factory=ErrorComplexityObjective)
    #: "dimensionless" (default) makes the prior informative: a free-dimension constant
    #: could otherwise absorb any unit mismatch.
    constant_policy: str = "dimensionless"
    #: soft mode: also add the penalty to the ``nmse`` term that error-complexity
    #: selection policies read (the raw error stays available as ``nmse_raw``).
    affects_selection: bool = True
    objective_id: str = "unit_prior/v1"
    violations: int = 0
    checked: int = 0

    def __post_init__(self) -> None:
        if self.constant_policy not in CONSTANT_POLICIES:
            raise ValueError(f"constant_policy must be one of {CONSTANT_POLICIES}")
        if self.mode not in MODES:
            raise ValueError(f"unit prior mode must be one of {MODES}")
        if self.target not in self.units:
            raise ValueError(f"unit prior needs the target's units ({self.target!r})")

    def check(self, equation: Expr):
        if self.constant_policy == "scale":
            core = _strip_scale(equation)
            if core is not equation:  # the root scale constant absorbs the target units
                chk = infer_units(core, self.units, constant_policy="dimensionless")
                return replace(chk, matches_target=None)
            return infer_units(equation, self.units, constant_policy="dimensionless",
                               target=self.target)
        return infer_units(equation, self.units, constant_policy=self.constant_policy,
                           target=self.target)

    def score(self, equation: Expr, context: ScoringContext) -> ScoreBreakdown:
        chk = self.check(equation)
        self.checked += 1
        ok = chk.consistent and chk.matches_target is not False
        if not ok:
            self.violations += 1
        if not ok and self.mode == "hard":
            return ScoreBreakdown(float("inf"), "constraint_violation",
                                  {"complexity": equation.complexity(context.grammar),
                                   "unit_penalty": float("inf")},
                                  ["constraint_violation", "units"], {"evaluations": 0},
                                  "unit prior: " + "; ".join(chk.violations or
                                                             (f"result is {chk.dim}",)))
        sb = self.inner.score(equation, context)
        pen = 0.0 if ok else self.weight
        terms = {**sb.terms, "unit_penalty": pen}
        if self.affects_selection and "nmse" in terms:
            terms["nmse_raw"] = terms["nmse"]
            terms["nmse"] = terms["nmse"] + pen
        flags = list(sb.flags) + (["units"] if not ok else [])
        return replace(sb, total=sb.total + pen, terms=terms, flags=flags)

    def stats(self) -> dict:
        return {"mode": self.mode, "weight": self.weight, "checked": self.checked,
                "violations": self.violations}
