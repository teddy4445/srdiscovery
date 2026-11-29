"""Gaussian mixture (independent events) and Gaussian HMM (ordered trajectories)
reconstructors, implemented in NumPy with EM / Baum–Welch.

Both are fitted only on the declared training rows, use only the declared
observed feature columns, and emit one latent coordinate per row:
``z_<id> = sum_k p(k | data) * rank(k)``, where components are ranked by their
mean of the first feature (a deterministic, label-switching-free ordering).
With ``output="posterior"`` they emit the posterior probabilities instead.
Parameters serialise to JSON so the latent transform survives artifact reload.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data.schema import ObservationSet


def _logpdf_diag(X: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    return -0.5 * (np.sum(np.log(2 * np.pi * var)) + np.sum((X - mean) ** 2 / var, axis=1))


def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


@dataclass
class _Base:
    features: list[str]
    n_components: int = 3
    seed: int = 0
    max_iter: int = 200
    tol: float = 1e-6
    output: str = "expected_rank"
    name: str = "z"
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    means_: np.ndarray | None = None
    vars_: np.ndarray | None = None
    weights_: np.ndarray | None = None
    order_: np.ndarray | None = None
    fit_info: dict = field(default_factory=dict)

    def _X(self, obs: ObservationSet) -> np.ndarray:
        missing = [f for f in self.features if f not in obs.columns]
        if missing:
            raise KeyError(f"reconstructor features not observed: {missing}")
        X = np.column_stack([obs.columns[f] for f in self.features])
        return (X - self.mean_) / self.scale_ if self.mean_ is not None else X

    def _standardise(self, X: np.ndarray) -> np.ndarray:
        self.mean_ = X.mean(0)
        s = X.std(0)
        self.scale_ = np.where(s > 0, s, 1.0)
        return (X - self.mean_) / self.scale_

    def _init(self, Z: np.ndarray) -> None:
        rng = np.random.default_rng(self.seed)
        K = self.n_components
        idx = rng.choice(len(Z), K, replace=False)
        self.means_ = Z[idx].copy()
        self.vars_ = np.tile(Z.var(0) + 1e-6, (K, 1))
        self.weights_ = np.full(K, 1.0 / K)

    def _latent(self, post: np.ndarray) -> dict[str, np.ndarray]:
        if self.output == "posterior":
            return {f"{self.name}_p{k}": post[:, self.order_[k]] for k in range(self.n_components)}
        ranks = np.empty(self.n_components)
        ranks[self.order_] = np.arange(self.n_components)
        return {self.name: post @ ranks}

    def _common_dict(self) -> dict:
        return {"features": list(self.features), "n_components": self.n_components,
                "seed": self.seed, "output": self.output, "name": self.name,
                "mean": self.mean_.tolist(), "scale": self.scale_.tolist(),
                "means": self.means_.tolist(), "vars": self.vars_.tolist(),
                "weights": self.weights_.tolist(), "order": self.order_.tolist(),
                "fit_info": self.fit_info}

    def _load_common(self, d: dict) -> None:
        self.mean_, self.scale_ = np.array(d["mean"]), np.array(d["scale"])
        self.means_, self.vars_ = np.array(d["means"]), np.array(d["vars"])
        self.weights_, self.order_ = np.array(d["weights"]), np.array(d["order"], dtype=int)
        self.fit_info = d.get("fit_info", {})


@dataclass
class GaussianMixtureReconstructor(_Base):
    reconstructor_id: str = "gaussian_mixture/v1"
    requires: str = "independent_events"

    def _log_resp(self, Z):
        lp = np.column_stack([np.log(self.weights_[k]) + _logpdf_diag(Z, self.means_[k], self.vars_[k])
                              for k in range(self.n_components)])
        ll = _logsumexp(lp, 1)
        return lp - ll[:, None], ll

    def fit(self, obs: ObservationSet, train_mask: np.ndarray):
        X = np.column_stack([obs.columns[f] for f in self.features])[train_mask]
        Z = self._standardise(X)
        self._init(Z)
        prev = -np.inf
        for it in range(self.max_iter):  # noqa: B007 - iteration count is reported
            lr, ll = self._log_resp(Z)
            r = np.exp(lr)
            nk = r.sum(0) + 1e-10
            self.weights_ = nk / nk.sum()
            self.means_ = (r.T @ Z) / nk[:, None]
            self.vars_ = np.maximum((r.T @ Z ** 2) / nk[:, None] - self.means_ ** 2, 1e-6)
            cur = float(ll.mean())
            if abs(cur - prev) < self.tol:
                break
            prev = cur
        self.order_ = np.argsort(self.means_[:, 0], kind="stable")
        self.fit_info = {"n_rows": int(train_mask.sum()), "iterations": it + 1,
                         "mean_log_likelihood": cur}
        return self

    def latent_columns(self, obs: ObservationSet) -> dict[str, np.ndarray]:
        lr, _ = self._log_resp(self._X(obs))
        return self._latent(np.exp(lr))

    def to_dict(self) -> dict:
        return {"kind": "gaussian_mixture", "reconstructor_id": self.reconstructor_id,
                **self._common_dict()}


@dataclass
class GaussianHMMReconstructor(_Base):
    reconstructor_id: str = "gaussian_hmm/v1"
    requires: str = "ordered_trajectories"
    trans_: np.ndarray | None = None
    start_: np.ndarray | None = None

    def _sequences(self, obs: ObservationSet, mask: np.ndarray | None = None):
        if obs.layout != "trajectory":
            raise ValueError("Gaussian HMM needs ordered trajectories")
        Z = self._X(obs)
        out = []
        for gid in sorted(set(obs.group_ids.tolist())):
            idx = np.flatnonzero(obs.group_ids == gid)
            if mask is not None and not mask[idx].all():
                if mask[idx].any():
                    raise ValueError("a trajectory straddles the training mask")
                continue
            idx = idx[np.argsort(obs.columns[obs.time][idx], kind="stable")]
            out.append((idx, Z[idx]))
        return out

    def _forward_backward(self, Zs):
        K = self.n_components
        logB = np.column_stack([_logpdf_diag(Zs, self.means_[k], self.vars_[k]) for k in range(K)])
        logA = np.log(self.trans_)
        T = len(Zs)
        la = np.empty((T, K))
        lb = np.zeros((T, K))
        la[0] = np.log(self.start_) + logB[0]
        for t in range(1, T):
            la[t] = logB[t] + _logsumexp(la[t - 1][:, None] + logA, 0)
        for t in range(T - 2, -1, -1):
            lb[t] = _logsumexp(logA + (logB[t + 1] + lb[t + 1])[None, :], 1)
        ll = float(_logsumexp(la[-1], 0))
        gamma = np.exp(la + lb - ll)
        xi = np.zeros((K, K))
        for t in range(T - 1):
            m = la[t][:, None] + logA + (logB[t + 1] + lb[t + 1])[None, :] - ll
            xi += np.exp(m)
        return gamma, xi, ll

    def fit(self, obs: ObservationSet, train_mask: np.ndarray):
        X = np.column_stack([obs.columns[f] for f in self.features])[train_mask]
        self._standardise(X)
        seqs = self._sequences(obs, train_mask)
        self._init(np.concatenate([z for _, z in seqs]))
        K = self.n_components
        self.trans_ = np.full((K, K), 0.1 / max(K - 1, 1))
        np.fill_diagonal(self.trans_, 0.9)
        self.start_ = np.full(K, 1.0 / K)
        prev = -np.inf
        for it in range(self.max_iter):  # noqa: B007 - iteration count is reported
            G, XI, S, tot = [], np.zeros((K, K)), np.zeros(K), 0.0
            Zall = []
            for _, z in seqs:
                g, xi, ll = self._forward_backward(z)
                G.append(g)
                Zall.append(z)
                XI += xi
                S += g[0]
                tot += ll
            Gc, Zc = np.concatenate(G), np.concatenate(Zall)
            nk = Gc.sum(0) + 1e-10
            self.means_ = (Gc.T @ Zc) / nk[:, None]
            self.vars_ = np.maximum((Gc.T @ Zc ** 2) / nk[:, None] - self.means_ ** 2, 1e-6)
            self.trans_ = (XI + 1e-6) / (XI + 1e-6).sum(1, keepdims=True)
            self.start_ = (S + 1e-6) / (S + 1e-6).sum()
            self.weights_ = nk / nk.sum()
            cur = tot / len(Zc)
            if abs(cur - prev) < self.tol:
                break
            prev = cur
        self.order_ = np.argsort(self.means_[:, 0], kind="stable")
        self.fit_info = {"n_rows": int(train_mask.sum()), "n_sequences": len(seqs),
                         "iterations": it + 1, "mean_log_likelihood": float(cur)}
        return self

    def latent_columns(self, obs: ObservationSet) -> dict[str, np.ndarray]:
        post = np.zeros((len(obs), self.n_components))
        for idx, z in self._sequences(obs):
            post[idx] = self._forward_backward(z)[0]
        return self._latent(post)

    def to_dict(self) -> dict:
        return {"kind": "gaussian_hmm", "reconstructor_id": self.reconstructor_id,
                **self._common_dict(), "trans": self.trans_.tolist(), "start": self.start_.tolist()}


def reconstructor_from_dict(d: dict):
    if d["kind"] == "gated_encoder":
        from .gated_encoder import GatedStaticDynamicEncoder

        return GatedStaticDynamicEncoder.from_dict(d)
    if d["kind"] == "ukf":
        from .ukf import UKFReconstructor

        cfg = {k: d[k] for k in ("model", "model_options", "prior", "prior_std", "process_std",
                                 "measurement_std", "name")}
        r = UKFReconstructor(**cfg)
        r.features, r.fit_info = d.get("features", []), d.get("fit_info", {})
        return r
    if d["kind"] == "pinn":
        from .pinn import PINNReconstructor

        cfg = {k: d[k] for k in ("model", "hidden", "steps", "lr", "physics_weight", "g", "seed",
                                 "name")}
        cfg.update({k: d[k] for k in ("model_options", "layers") if k in d})
        return PINNReconstructor(**cfg)
    common = {k: d[k] for k in ("features", "n_components", "seed", "output", "name")}
    if d["kind"] == "gaussian_mixture":
        r = GaussianMixtureReconstructor(**common)
    elif d["kind"] == "gaussian_hmm":
        r = GaussianHMMReconstructor(**common)
        r.trans_, r.start_ = np.array(d["trans"]), np.array(d["start"])
    else:
        raise ValueError(f"unknown reconstructor kind {d['kind']!r}")
    r._load_common(d)
    return r


RECONSTRUCTORS = {"gaussian_mixture": GaussianMixtureReconstructor,
                  "gaussian_hmm": GaussianHMMReconstructor}
