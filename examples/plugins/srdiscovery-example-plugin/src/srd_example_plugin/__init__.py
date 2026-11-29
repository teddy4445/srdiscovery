"""Example srdiscovery plugin (see docs/tutorials/plugins.md).

* ``RandomSamplingSearch`` - samples random trees from the problem grammar, refits
  their constants with the library's affine fit, and keeps a Pareto archive. It is a
  deliberately simple baseline showing the full engine contract.
* ``PCAReconstructor`` - a RIED reconstructor that exposes the first principal
  components of the observed features as latent columns.
"""

from __future__ import annotations

import numpy as np

from srdiscovery import __version__ as SRD_VERSION
from srdiscovery.expressions import Call, Const, Var, get_operator
from srdiscovery.search import (
    BackendCapabilities,
    Candidate,
    CandidateSet,
    ErrorComplexityObjective,
    ParetoArchive,
    ScoringContext,
    SearchBudget,
)

__all__ = ["PCAReconstructor", "RandomSamplingSearch"]


class RandomSamplingSearch:
    engine_id = "random_sampling"

    def __init__(self, n_constants: int = 3) -> None:
        self.n_constants = n_constants

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            engine_id=self.engine_id, version="0.1.0+srd" + SRD_VERSION,
            equation_forms=("explicit_map", "ode_rhs"), seed_control=True,
            budget_types=("max_generations", "max_evaluations"),
            coupling_modes=("native_fit", "in_search"))

    def _tree(self, rng, grammar, variables, depth):
        unary = sorted(o for o in grammar.operators if get_operator(o).arity == 1)
        binary = sorted(o for o in grammar.operators if get_operator(o).arity == 2)
        if depth <= 1 or rng.random() < 0.3:
            return Var(variables[rng.integers(len(variables))]) if rng.random() < 0.7 else \
                Const(float(np.round(rng.uniform(-2, 2), 3)))
        if unary and rng.random() < 0.25:
            return Call(unary[rng.integers(len(unary))],
                        (self._tree(rng, grammar, variables, depth - 1),))
        op = binary[rng.integers(len(binary))]
        return Call(op, (self._tree(rng, grammar, variables, depth - 1),
                         self._tree(rng, grammar, variables, depth - 1)))

    def search(self, problem, budget: SearchBudget | None = None, *, seed: int,
               evaluator=None) -> CandidateSet:
        budget = budget or SearchBudget()
        rng = np.random.default_rng(seed)
        coupling = "in_search" if evaluator is not None else "native_fit"
        evaluator = evaluator or ErrorComplexityObjective()
        ctx = ScoringContext(problem.train, problem.y_train, "train", problem.grammar, problem)
        n = budget.max_evaluations or (budget.max_generations or 10) * (budget.population_size or 50)
        archive = ParetoArchive()
        invalid = 0
        for _ in range(int(n)):
            e = self._tree(rng, problem.grammar, problem.variables, problem.grammar.max_depth)
            sb = evaluator.score(e, ctx)
            if not sb.valid:
                invalid += 1
                continue
            archive.add(Candidate(e, sb, e.complexity(problem.grammar), origin="random"))
        return CandidateSet(archive.members(), self.engine_id, "max_evaluations", budget,
                            {"evaluations": float(n)}, coupling,
                            invalid_counts={"invalid": invalid})


class PCAReconstructor:
    """Latent columns ``pca0..`` = principal components of standardized features (train fit)."""

    reconstructor_id = "pca_latent_plugin/v1"
    requires = "any"

    def __init__(self, features: list[str], n_components: int = 1, name: str = "pca") -> None:
        self.features, self.n_components, self.name = list(features), n_components, name

    def fit(self, obs, train_mask):
        X = np.column_stack([obs.columns[f] for f in self.features])[np.asarray(train_mask)]
        self.mean_, self.std_ = X.mean(0), X.std(0) + 1e-12
        _, _, vt = np.linalg.svd((X - self.mean_) / self.std_, full_matrices=False)
        self.components_ = vt[: self.n_components]
        return self

    def latent_columns(self, obs) -> dict[str, np.ndarray]:
        X = np.column_stack([obs.columns[f] for f in self.features])
        Z = ((X - self.mean_) / self.std_) @ self.components_.T
        return {f"{self.name}{i}": Z[:, i] for i in range(Z.shape[1])}

    def to_dict(self) -> dict:
        return {"kind": "pca_latent_plugin", "features": self.features,
                "n_components": self.n_components, "name": self.name,
                "mean": self.mean_.tolist(), "std": self.std_.tolist(),
                "components": self.components_.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> PCAReconstructor:
        r = cls(d["features"], d["n_components"], d["name"])
        r.mean_, r.std_ = np.asarray(d["mean"]), np.asarray(d["std"])
        r.components_ = np.asarray(d["components"])
        return r

