"""Grouped genetic feature selection (after SciMED, Keren et al. 2023).

Chooses exactly one feature from each user-declared group (plus any fixed
features) with a small genetic algorithm whose fitness is the K-fold
cross-validated R² of an AutoML/teacher model on the training partition.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass
class FeatureSelectionResult:
    selected: list[str]
    cv_r2: float
    evaluations: int
    history: list[float] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"selected": self.selected, "cv_r2": self.cv_r2, "evaluations": self.evaluations,
                "history": self.history, "top_scores": dict(sorted(
                    self.scores.items(), key=lambda kv: -kv[1])[:10])}


def cv_r2(model: str, options: dict, X: np.ndarray, y: np.ndarray, *, folds: int, seed: int) -> float:
    from ...distillation.teachers import make_teacher

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    sse, sst = 0.0, 0.0
    for f in range(folds):
        te = order[f::folds]
        tr = np.setdiff1d(order, te)
        pred = make_teacher(model, **options).fit(X[tr], y[tr]).predict(X[te])
        sse += float(np.sum((pred - y[te]) ** 2))
        sst += float(np.sum((y[te] - y[tr].mean()) ** 2))
    return 1.0 - sse / sst if sst > 0 else float("nan")


@dataclass
class GroupedGeneticFeatureSelector:
    groups: Sequence[Sequence[str]]
    fixed: Sequence[str] = ()
    model: str = "knn"
    model_options: dict = field(default_factory=dict)
    folds: int = 5
    population: int = 16
    generations: int = 8
    p_mutation: float = 0.2
    seed: int = 0

    def select(self, X: Mapping[str, np.ndarray], y: np.ndarray) -> FeatureSelectionResult:
        groups = [list(g) for g in self.groups]
        if not groups:
            raise ValueError("feature selection needs at least one group")
        for g in groups:
            if not g:
                raise ValueError("empty feature group")
            for f in g:
                if f not in X:
                    raise KeyError(f"feature {f!r} not in data")
        rng = np.random.default_rng(self.seed)
        cache: dict[tuple, float] = {}

        def feats(ch: tuple) -> list[str]:
            return list(self.fixed) + [groups[i][j] for i, j in enumerate(ch)]

        def fitness(ch: tuple) -> float:
            if ch not in cache:
                cols = feats(ch)
                M = np.column_stack([X[c] for c in cols])
                v = cv_r2(self.model, self.model_options, M, np.asarray(y, float),
                          folds=self.folds, seed=self.seed)
                cache[ch] = v if np.isfinite(v) else -np.inf
            return cache[ch]

        n_combos = int(np.prod([len(g) for g in groups]))
        pop = {tuple(int(rng.integers(len(g))) for g in groups)
               for _ in range(min(self.population, n_combos) * 3)}
        pop = sorted(pop)[: self.population]
        history = []
        for _ in range(self.generations):
            ranked = sorted(pop, key=lambda c: (-fitness(c), c))
            history.append(fitness(ranked[0]))
            elite = ranked[: max(2, len(ranked) // 2)]
            children = list(elite)
            while len(children) < self.population and len(cache) < n_combos * 4:
                a = elite[int(rng.integers(len(elite)))]
                b = elite[int(rng.integers(len(elite)))]
                child = tuple(a[i] if rng.random() < 0.5 else b[i] for i in range(len(groups)))
                child = tuple(int(rng.integers(len(groups[i]))) if rng.random() < self.p_mutation
                              else child[i] for i in range(len(groups)))
                children.append(child)
            pop = sorted(set(children))
        best = sorted(cache, key=lambda c: (-cache[c], c))[0]
        return FeatureSelectionResult(feats(best), float(cache[best]), len(cache), history,
                                      {",".join(feats(c)): float(v) for c, v in cache.items()})
