"""scikit-learn compatible estimator.

>>> from srdiscovery.sklearn import SymbolicRegressor
>>> est = SymbolicRegressor(engine="native_gp", budget={"max_generations": 20}).fit(X, y)
>>> est.predict(X_new), est.equation_, est.score(X_test, y_test)

The estimator follows the scikit-learn API (``get_params`` / ``set_params``, ``fit``
returns ``self``, fitted attributes end in ``_``, ``score`` is R²) so it works in
``Pipeline``, ``cross_val_score`` and ``GridSearchCV``. scikit-learn itself is optional:
without it the estimator still works, it just does not inherit from ``BaseEstimator``.
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np

try:  # pragma: no cover - exercised in the integration env
    from sklearn.base import BaseEstimator, RegressorMixin
except ImportError:  # pragma: no cover
    class BaseEstimator:  # type: ignore[no-redef]
        """Minimal stand-in providing get_params / set_params."""

        @classmethod
        def _get_param_names(cls) -> list[str]:
            sig = inspect.signature(cls.__init__)
            return [p for p in sig.parameters if p != "self"]

        def get_params(self, deep: bool = True) -> dict[str, Any]:
            return {k: getattr(self, k) for k in self._get_param_names()}

        def set_params(self, **params):
            for k, v in params.items():
                if k not in self._get_param_names():
                    raise ValueError(f"invalid parameter {k!r}")
                setattr(self, k, v)
            return self

    class RegressorMixin:  # type: ignore[no-redef]
        def score(self, X, y, sample_weight=None) -> float:
            y = np.asarray(y, float)
            pred = self.predict(X)  # type: ignore[attr-defined]
            w = np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, float)
            ss_res = float(np.sum(w * (y - pred) ** 2))
            ss_tot = float(np.sum(w * (y - np.average(y, weights=w)) ** 2))
            return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


__all__ = ["SymbolicRegressor"]


class SymbolicRegressor(RegressorMixin, BaseEstimator):
    """Symbolic regression as a scikit-learn regressor.

    Parameters mirror ``srdiscovery.fit``: ``engine`` (any registered engine),
    ``grammar`` (dict or ``Grammar``), ``budget``,
    ``selection``, ``engine_options``, ``validation_fraction`` (inner selection split taken
    from the training data) and ``random_state`` (the search seed). ``feature_names``
    overrides the column names used in the equation (default: ``feature_names_in_`` of a
    DataFrame, else ``x0, x1, …``)."""

    def __init__(self, engine: str = "native_gp", grammar=None, budget=None, selection=None,
                 engine_options: dict | None = None, validation_fraction: float = 0.25,
                 random_state: int = 0, feature_names=None):
        self.engine = engine
        self.grammar = grammar
        self.budget = budget
        self.selection = selection
        self.engine_options = engine_options
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.feature_names = feature_names

    def _names(self, X, n_features: int) -> list[str]:
        if self.feature_names is not None:
            return [str(n) for n in self.feature_names]
        cols = getattr(X, "columns", None)
        if cols is not None:
            names = [str(c) for c in cols]
            if all(n.isidentifier() for n in names):
                return names
        return [f"x{i}" for i in range(n_features)]

    def fit(self, X, y):
        from .api import fit as _fit

        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        names = self._names(X, arr.shape[1])
        if len(names) != arr.shape[1]:
            raise ValueError("feature_names does not match the number of columns")
        y = np.asarray(y, dtype=float).ravel()
        if len(y) != len(arr):
            raise ValueError("X and y have different numbers of rows")
        seed = int(self.random_state) if self.random_state is not None else 0
        res = _fit(arr, y, engine=self.engine, grammar=self.grammar, seed=seed,
                   budget=self.budget, variable_names=names,
                   validation_fraction=self.validation_fraction, selection=self.selection,
                   engine_options=self.engine_options)
        self.result_ = res
        self.equation_ = res.best_equation
        self.n_features_in_ = arr.shape[1]
        self.feature_names_in_ = np.asarray(names, dtype=object)
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "equation_"):
            raise RuntimeError("this SymbolicRegressor is not fitted yet; call fit first")

    def predict(self, X) -> np.ndarray:
        self._check_fitted()
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {arr.shape[1]} features, expected {self.n_features_in_}")
        cols = {n: arr[:, i] for i, n in enumerate(self.feature_names_in_)}
        out = np.asarray(self.equation_.evaluate(cols), dtype=float)
        return np.broadcast_to(out, (len(arr),)).copy()

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return str(self.equation_) if hasattr(self, "equation_") else super().__repr__()

    def to_latex(self) -> str:
        self._check_fitted()
        return self.equation_.to_latex()
