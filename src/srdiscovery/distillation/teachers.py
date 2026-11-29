"""Teacher regressors for distillation and AutoML surrogates.

Core (NumPy only): ``knn``, ``poly_ridge``, ``mlp``. Optional: ``random_forest``
(scikit-learn), ``xgboost`` (xgboost), ``tpot`` (TPOT AutoML; XGBoost teacher
"via TPOT"). All teachers standardise
inputs with statistics from the data they are fitted on and are deterministic
for a given seed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


class TeacherUnavailable(ImportError):
    pass


@dataclass
class _Scaler:
    mean: np.ndarray | None = None
    std: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> _Scaler:
        self.mean = X.mean(axis=0)
        s = X.std(axis=0)
        self.std = np.where(s > 0, s, 1.0)
        return self

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std


class TeacherRegressor:
    teacher_id = "base"

    def fit(self, X: np.ndarray, y: np.ndarray) -> TeacherRegressor:
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def describe(self) -> dict:
        return {"teacher_id": self.teacher_id}


@dataclass
class KNNTeacher(TeacherRegressor):
    k: int = 3
    weights: str = "distance"
    teacher_id: str = "knn"
    _X: np.ndarray | None = field(default=None, repr=False)
    _y: np.ndarray | None = field(default=None, repr=False)
    _sc: _Scaler = field(default_factory=_Scaler, repr=False)

    def fit(self, X, y):
        X = np.asarray(X, float)
        self._sc.fit(X)
        self._X, self._y = self._sc(X), np.asarray(y, float)
        return self

    def predict(self, X):
        Z = self._sc(np.asarray(X, float))
        out = np.empty(len(Z))
        k = min(self.k, len(self._X))
        for i in range(0, len(Z), 512):
            d = np.sqrt(((Z[i:i + 512, None, :] - self._X[None, :, :]) ** 2).sum(-1))
            idx = np.argsort(d, axis=1, kind="stable")[:, :k]
            dd = np.take_along_axis(d, idx, 1)
            if self.weights == "distance":
                w = 1.0 / np.maximum(dd, 1e-12)
                exact = dd < 1e-12
                w = np.where(exact.any(1, keepdims=True), exact.astype(float), w)
            else:
                w = np.ones_like(dd)
            out[i:i + 512] = (w * self._y[idx]).sum(1) / w.sum(1)
        return out

    def describe(self):
        return {"teacher_id": self.teacher_id, "k": self.k, "weights": self.weights}


@dataclass
class PolyRidgeTeacher(TeacherRegressor):
    degree: int = 2
    alpha: float = 1e-3
    teacher_id: str = "poly_ridge"
    _coef: np.ndarray | None = field(default=None, repr=False)
    _sc: _Scaler = field(default_factory=_Scaler, repr=False)

    def _features(self, Z):
        cols = [np.ones(len(Z))] + [Z[:, i] for i in range(Z.shape[1])]
        if self.degree >= 2:
            for i in range(Z.shape[1]):
                for j in range(i, Z.shape[1]):
                    cols.append(Z[:, i] * Z[:, j])
        if self.degree >= 3:
            for i in range(Z.shape[1]):
                cols.append(Z[:, i] ** 3)
        return np.column_stack(cols)

    def fit(self, X, y):
        X = np.asarray(X, float)
        self._sc.fit(X)
        F = self._features(self._sc(X))
        A = F.T @ F + self.alpha * np.eye(F.shape[1])
        self._coef = np.linalg.solve(A, F.T @ np.asarray(y, float))
        return self

    def predict(self, X):
        return self._features(self._sc(np.asarray(X, float))) @ self._coef

    def describe(self):
        return {"teacher_id": self.teacher_id, "degree": self.degree, "alpha": self.alpha}


@dataclass
class MLPTeacher(TeacherRegressor):
    """Fully connected ReLU MLP trained with Adam on MSE (NumPy implementation).

    Widths, learning rate, batch size and epochs are configurable. Inputs and
    targets are standardised internally (training statistics).
    """

    hidden: tuple[int, ...] = (32, 32)
    lr: float = 0.01
    epochs: int = 300
    batch_size: int = 128
    seed: int = 0
    teacher_id: str = "mlp"
    weights: list = field(default_factory=list, repr=False)
    _sc: _Scaler = field(default_factory=_Scaler, repr=False)
    _ymean: float = 0.0
    _ystd: float = 1.0
    history: list = field(default_factory=list, repr=False)

    def _forward(self, Z, upto: int | None = None):
        acts = [Z]
        h = Z
        n_layers = len(self.weights)
        for li, (W, b) in enumerate(self.weights):
            h = h @ W + b
            if li < n_layers - 1:
                h = np.maximum(h, 0.0)
            acts.append(h)
            if upto is not None and li == upto:
                break
        return acts

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self._sc.fit(X)
        Z = self._sc(X)
        self._ymean, self._ystd = float(y.mean()), float(y.std() or 1.0)
        t = (y - self._ymean) / self._ystd
        rng = np.random.default_rng(self.seed)
        sizes = [Z.shape[1], *self.hidden, 1]
        params: list[np.ndarray] = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            params += [rng.normal(0, np.sqrt(2.0 / a), (a, b)), np.zeros(b)]
        mom = [np.zeros_like(p) for p in params]
        vel = [np.zeros_like(p) for p in params]
        b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
        n = len(Z)
        self.weights = [(params[i], params[i + 1]) for i in range(0, len(params), 2)]
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for s0 in range(0, n, self.batch_size):
                idx = perm[s0:s0 + self.batch_size]
                acts = self._forward(Z[idx])
                grad = 2.0 * (acts[-1][:, 0] - t[idx])[:, None] / len(idx)
                grads: list = [None] * len(params)
                for li in range(len(self.weights) - 1, -1, -1):
                    W, _ = self.weights[li]
                    grads[2 * li] = acts[li].T @ grad
                    grads[2 * li + 1] = grad.sum(0)
                    if li > 0:
                        grad = (grad @ W.T) * (acts[li] > 0)
                step += 1
                for i, g in enumerate(grads):
                    mom[i] = b1 * mom[i] + (1 - b1) * g
                    vel[i] = b2 * vel[i] + (1 - b2) * g * g
                    params[i] = params[i] - self.lr * (mom[i] / (1 - b1 ** step)) / (
                        np.sqrt(vel[i] / (1 - b2 ** step)) + eps)
                self.weights = [(params[i], params[i + 1]) for i in range(0, len(params), 2)]
            pred = self._forward(Z)[-1][:, 0]
            self.history.append(float(np.mean((pred - t) ** 2)))
        return self

    def predict(self, X):
        return self._forward(self._sc(np.asarray(X, float)))[-1][:, 0] * self._ystd + self._ymean

    def hidden_activations(self, X, layer: int = -1) -> np.ndarray:
        """Post-ReLU activations of a hidden layer (default: the final hidden layer)."""
        n_hidden = len(self.hidden)
        li = n_hidden + layer if layer < 0 else layer
        return self._forward(self._sc(np.asarray(X, float)), upto=li)[li + 1]

    def output_layer(self) -> tuple[np.ndarray, float]:
        """Final linear layer mapped back to the original target scale."""
        W, b = self.weights[-1]
        return W[:, 0] * self._ystd, float(b[0] * self._ystd + self._ymean)

    def describe(self):
        return {"teacher_id": self.teacher_id, "hidden": list(self.hidden), "lr": self.lr,
                "epochs": self.epochs, "batch_size": self.batch_size, "seed": self.seed,
                "final_train_mse_std": self.history[-1] if self.history else None}


class _SklearnLike(TeacherRegressor):
    def __init__(self, est, teacher_id: str, params: dict):
        self.est, self.teacher_id, self.params = est, teacher_id, params

    def fit(self, X, y):
        self.est.fit(np.asarray(X, float), np.asarray(y, float))
        return self

    def predict(self, X):
        return np.asarray(self.est.predict(np.asarray(X, float)), dtype=float)

    def describe(self):
        return {"teacher_id": self.teacher_id, **self.params}


def _random_forest(seed: int = 0, n_estimators: int = 200, **kw):
    try:
        from sklearn.ensemble import RandomForestRegressor
    except ImportError as exc:
        raise TeacherUnavailable("random_forest needs scikit-learn (extra 'ml')") from exc
    return _SklearnLike(RandomForestRegressor(n_estimators=n_estimators, random_state=seed, n_jobs=1,
                                              **kw), "random_forest",
                        {"n_estimators": n_estimators, "seed": seed, **kw})


def _xgboost(seed: int = 0, **kw):
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise TeacherUnavailable("xgboost teacher needs the 'automl' extra") from exc
    return _SklearnLike(XGBRegressor(random_state=seed, n_jobs=1, **kw), "xgboost",
                        {"seed": seed, **kw})


class _TPOTTeacher(TeacherRegressor):
    """TPOT 1.x with an in-process Dask client (no worker processes, so it runs inside
    sandboxes and under the study runner's worker processes). ``search_space``: ``None``
    (TPOT's default regressor space) or an estimator name such as ``"XGBRegressor"``
    (an XGBoost teacher tuned by TPOT)."""

    def __init__(self, teacher_id: str, seed: int = 0, max_time_mins: float = 15.0,
                 search_space: str | None = None, cv: int = 5, **kw):
        self.teacher_id = teacher_id
        self.params = {"seed": seed, "max_time_mins": max_time_mins,
                       "search_space": search_space, "cv": cv, **kw}
        self.model = None

    def fit(self, X, y):
        from distributed import Client, LocalCluster
        from tpot import TPOTRegressor

        p = dict(self.params)
        seed, space = p.pop("seed"), p.pop("search_space")
        kw = {}
        if space is not None:
            from tpot.config import get_search_space

            kw["search_space"] = get_search_space(space, random_state=seed)
        cluster = LocalCluster(processes=False, n_workers=1, threads_per_worker=1,
                               dashboard_address=None)
        client = Client(cluster)
        try:
            self.model = TPOTRegressor(random_state=seed, n_jobs=1, verbose=0, client=client,
                                       **kw, **p)
            self.model.fit(np.asarray(X, float), np.asarray(y, float))
            self.pipeline_ = self.model.fitted_pipeline_
        finally:
            client.close()
            cluster.close()
        return self

    def predict(self, X):
        return np.asarray(self.pipeline_.predict(np.asarray(X, float)), dtype=float)

    def describe(self):
        return {"teacher_id": self.teacher_id, **self.params,
                "fitted_pipeline": str(getattr(self, "pipeline_", None))[:500]}


def _tpot_available():
    try:
        import distributed  # noqa: F401
        import tpot  # noqa: F401
    except ImportError as exc:
        raise TeacherUnavailable("tpot teacher needs the 'automl' extra (TPOT)") from exc


def _tpot(seed: int = 0, max_time_mins: float = 15.0, **kw):
    _tpot_available()
    return _TPOTTeacher("tpot", seed, max_time_mins, **kw)


def _xgboost_tpot(seed: int = 0, max_time_mins: float = 15.0, **kw):
    """XGBoost hyperparameters tuned by TPOT within ``max_time_mins``."""
    _tpot_available()
    try:
        import xgboost  # noqa: F401
    except ImportError as exc:
        raise TeacherUnavailable("xgboost_tpot teacher needs the 'automl' extra") from exc
    return _TPOTTeacher("xgboost_tpot", seed, max_time_mins, search_space="XGBRegressor", **kw)


TEACHERS: dict[str, Callable[..., TeacherRegressor]] = {
    "knn": KNNTeacher,
    "poly_ridge": PolyRidgeTeacher,
    "mlp": MLPTeacher,
    "random_forest": _random_forest,
    "xgboost": _xgboost,
    "tpot": _tpot,
    "xgboost_tpot": _xgboost_tpot,
}


def make_teacher(name: str, **options) -> TeacherRegressor:
    if name not in TEACHERS:
        raise KeyError(f"unknown teacher {name!r}; known: {sorted(TEACHERS)}")
    if name == "mlp" and "hidden" in options:
        options["hidden"] = tuple(options["hidden"])
    return TEACHERS[name](**options)


def teacher_available(name: str) -> tuple[bool, str | None]:
    try:
        make_teacher(name)
        return True, None
    except TeacherUnavailable as exc:
        return False, str(exc)


def cross_fit_predictions(name: str, options: dict, X: np.ndarray, y: np.ndarray, *, folds: int,
                          seed: int) -> np.ndarray:
    """Out-of-fold teacher predictions (each row predicted by a model that did not see it)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    out = np.empty(len(y))
    for f in range(folds):
        test = order[f::folds]
        train = np.setdiff1d(order, test)
        t = make_teacher(name, **options).fit(X[train], y[train])
        out[test] = t.predict(X[test])
    return out
