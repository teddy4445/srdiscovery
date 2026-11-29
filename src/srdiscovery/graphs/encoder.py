"""Self-supervised GCN autoencoder, trained on the training graph only, then frozen.

``architecture="gcn"`` (default) follows the graph autoencoder of Lazebnik & Liberzon
(table-to-graph SR, Sci. Rep. 2026; Methods, "Graph
embedding implementation"): encoder ``H = ReLU(Â F W1) W2``, per-node MLP decoder
``F̂ = g(H)``, loss ``λr ||F̂ - F||² + λs ||∇t F̂ - ∇t F||²`` (temporal finite
differences along the graph's temporal edges). Only one propagation ``Â F`` is needed,
so it is precomputed sparsely and graph size is not limited.

``architecture="reference-v1"`` is the earlier variant (``Z = Â tanh(Â X W0) W1``,
linear decoder, embedding smoothness), kept for old artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..nn import adam, from_json, to_json
from .builders import SpatiotemporalGraph


@dataclass
class FrozenGraphEncoder:
    params: dict
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    train_fingerprint: str
    config: dict = field(default_factory=dict)
    history: list = field(default_factory=list)

    def encode(self, graph: SpatiotemporalGraph, X: np.ndarray) -> np.ndarray:
        A = graph.normalized()
        Xs = (np.asarray(X, float) - self.feature_mean) / self.feature_scale
        if self.config.get("architecture", "reference-v1") == "gcn":
            return np.maximum(A @ Xs @ self.params["W1"], 0.0) @ self.params["W2"]
        H = np.tanh(A @ (Xs @ self.params["W0"]))
        return A @ (H @ self.params["W1"])

    def to_dict(self) -> dict:
        return {"params": to_json(self.params), "feature_mean": self.feature_mean.tolist(),
                "feature_scale": self.feature_scale.tolist(),
                "train_fingerprint": self.train_fingerprint, "config": self.config,
                "final_loss": self.history[-1] if self.history else None}

    @classmethod
    def from_dict(cls, d: dict) -> FrozenGraphEncoder:
        return cls(from_json(d["params"]), np.asarray(d["feature_mean"]),
                   np.asarray(d["feature_scale"]), d["train_fingerprint"], d.get("config", {}))


@dataclass
class GraphAutoencoder:
    hidden: int = 8
    embedding: int = 4
    temporal_weight: float = 0.5
    steps: int = 150
    lr: float = 0.02
    seed: int = 0
    architecture: str = "gcn"
    decoder_hidden: int = 16

    def fit(self, graph: SpatiotemporalGraph, X: np.ndarray) -> FrozenGraphEncoder:
        import autograd.numpy as anp

        from .._deprecations import resolve

        self.architecture = resolve("architecture", self.architecture)
        X = np.asarray(X, float)
        mu, sd = X.mean(0), np.where(X.std(0) > 0, X.std(0), 1.0)
        Xs = (X - mu) / sd
        if self.architecture == "gcn":
            return self._fit_gcn(graph, Xs, mu, sd)
        if self.architecture != "reference-v1":
            raise ValueError("architecture must be 'gcn' or 'reference-v1'")
        A = graph.normalized().toarray() if graph.adjacency.shape[0] <= 4000 else None
        if A is None:
            raise ValueError("training graph too large for the dense reference encoder")
        AX = A @ Xs
        ia, ib = graph.temporal_pairs()
        rng = np.random.default_rng(self.seed)
        f = X.shape[1]
        params = {"W0": rng.normal(0, 1 / np.sqrt(f), (f, self.hidden)),
                  "W1": rng.normal(0, 1 / np.sqrt(self.hidden), (self.hidden, self.embedding)),
                  "D": rng.normal(0, 1 / np.sqrt(self.embedding), (self.embedding, f))}

        def loss(p):
            H = anp.tanh(anp.dot(AX, p["W0"]))
            Z = anp.dot(A, anp.dot(H, p["W1"]))
            rec = anp.mean((anp.dot(Z, p["D"]) - Xs) ** 2)
            tc = anp.mean((Z[ia] - Z[ib]) ** 2) if len(ia) else 0.0
            return rec + self.temporal_weight * tc

        params, hist = adam(loss, params, steps=self.steps, lr=self.lr)
        enc = FrozenGraphEncoder({k: params[k] for k in ("W0", "W1")}, mu, sd,
                                 graph.fingerprint(), self.__dict__.copy(), hist)
        return enc


def _gcn_fit_impl(self, graph, Xs, mu, sd):
    import autograd.numpy as anp

    AX = np.asarray(graph.normalized() @ Xs)
    ia, ib = graph.temporal_pairs()
    rng = np.random.default_rng(self.seed)
    f = Xs.shape[1]
    p = {"W1": rng.normal(0, np.sqrt(2.0 / f), (f, self.hidden)),
         "W2": rng.normal(0, 1 / np.sqrt(self.hidden), (self.hidden, self.embedding)),
         "D1": rng.normal(0, 1 / np.sqrt(self.embedding), (self.embedding, self.decoder_hidden)),
         "c1": np.zeros(self.decoder_hidden),
         "D2": rng.normal(0, 1 / np.sqrt(self.decoder_hidden), (self.decoder_hidden, f))}
    dX = Xs[ib] - Xs[ia] if len(ia) else None

    def loss(q):
        H = anp.dot(anp.maximum(anp.dot(AX, q["W1"]), 0.0), q["W2"])
        R = anp.dot(anp.tanh(anp.dot(H, q["D1"]) + q["c1"]), q["D2"])
        rec = anp.mean((R - Xs) ** 2)
        tmp = anp.mean(((R[ib] - R[ia]) - dX) ** 2) if dX is not None else 0.0
        return rec + self.temporal_weight * tmp

    p, hist = adam(loss, p, steps=self.steps, lr=self.lr)
    return FrozenGraphEncoder({k: p[k] for k in ("W1", "W2")}, mu, sd, graph.fingerprint(),
                              self.__dict__.copy(), hist)


GraphAutoencoder._fit_gcn = _gcn_fit_impl


def mmd_rbf(a: np.ndarray, b: np.ndarray, *, max_points: int = 300, seed: int = 0) -> float:
    """Squared MMD with an RBF kernel (median heuristic bandwidth), subsampled."""
    rng = np.random.default_rng(seed)
    if len(a) > max_points:
        a = a[rng.choice(len(a), max_points, replace=False)]
    if len(b) > max_points:
        b = b[rng.choice(len(b), max_points, replace=False)]
    z = np.vstack([a, b])
    d2 = ((z[:, None, :] - z[None, :, :]) ** 2).sum(-1)
    bw = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
    K = np.exp(-d2 / bw)
    n = len(a)
    return float(K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean())
