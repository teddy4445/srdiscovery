"""Gated static/dynamic encoder (static/dynamic latent split after RIED; CPU version).

Per row ``e = tanh(X We + be)``; dynamic latents ``z_d = e Wd``; static latents
``z_s`` = run mean of ``e Ws`` (one value per run). Sigmoid gates ``g_s, g_d``
scale every latent coordinate. Losses (trained on training runs only):

* masked recovery – reconstruct masked observed entries from unmasked entries
  and the gated latents;
* temporal prediction – predict the next row's features within a run;
* static consistency – static latents from the two halves of a run agree;
* gate sparsity – ``lambda_g * sum(gates)`` (adaptive latent dimensionality).

Coordinates whose gate exceeds ``gate_threshold`` are emitted as
``zs<k>`` / ``zd<k>``; they are learned coordinates, not identified physical
variables, and are exported as such.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data.schema import ObservationSet
from ..nn import adam, from_json, to_json


@dataclass
class GatedStaticDynamicEncoder:
    features: list[str]
    n_static: int = 2
    n_dynamic: int = 2
    hidden: int = 12
    mask_rate: float = 0.25
    w_recovery: float = 1.0
    w_temporal: float = 0.5
    w_static: float = 0.5
    gate_sparsity: float = 0.01
    gate_threshold: float = 0.1
    steps: int = 300
    lr: float = 0.02
    seed: int = 0
    name: str = "z"
    reconstructor_id: str = "gated_encoder/v1"
    requires: str = "any"
    params: dict = field(default_factory=dict, repr=False)
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    fit_info: dict = field(default_factory=dict)

    def _runs(self, obs: ObservationSet, mask: np.ndarray):
        gids = obs.group_ids if obs.group_ids is not None else obs.sample_ids
        rows = np.flatnonzero(mask)
        order = rows
        if obs.time is not None:
            order = rows[np.lexsort((obs.columns[obs.time][rows], gids[rows]))]
        else:
            order = rows[np.argsort(gids[rows], kind="stable")]
        labels = gids[order]
        uniq, inv = np.unique(labels, return_inverse=True)
        return order, inv, len(uniq)

    def fit(self, obs: ObservationSet, train_mask: np.ndarray):
        import autograd.numpy as anp

        order, run_idx, n_runs = self._runs(obs, np.asarray(train_mask, bool))
        X = np.column_stack([obs.columns[f][order] for f in self.features])
        self.mean_, sd = X.mean(0), X.std(0)
        self.scale_ = np.where(sd > 0, sd, 1.0)
        Xs = (X - self.mean_) / self.scale_
        rng = np.random.default_rng(self.seed)
        n, f = Xs.shape
        M = (rng.random((n, f)) < self.mask_rate).astype(float)  # 1 = masked
        R = np.zeros((n_runs, n))
        R[run_idx, np.arange(n)] = 1.0
        B = (R > 0).T.astype(float)  # [rows, runs] membership
        R = R / R.sum(1, keepdims=True)
        pos = np.zeros(n)
        for r in range(n_runs):
            idx = np.flatnonzero(run_idx == r)
            pos[idx] = np.arange(len(idx)) / max(len(idx), 1)
        H1 = np.zeros((n_runs, n))
        H2 = np.zeros((n_runs, n))
        H1[run_idx[pos < 0.5], np.flatnonzero(pos < 0.5)] = 1
        H2[run_idx[pos >= 0.5], np.flatnonzero(pos >= 0.5)] = 1
        H1 = H1 / np.maximum(H1.sum(1, keepdims=True), 1)
        H2 = H2 / np.maximum(H2.sum(1, keepdims=True), 1)
        nxt = np.array([i + 1 if i + 1 < n and run_idx[i + 1] == run_idx[i] else -1
                        for i in range(n)])
        has_next = nxt >= 0
        k = self.n_static + self.n_dynamic
        p = {"We": rng.normal(0, 1 / np.sqrt(f), (f, self.hidden)), "be": np.zeros(self.hidden),
             "Ws": rng.normal(0, 1 / np.sqrt(self.hidden), (self.hidden, self.n_static)),
             "Wd": rng.normal(0, 1 / np.sqrt(self.hidden), (self.hidden, self.n_dynamic)),
             "gs": np.zeros(self.n_static), "gd": np.zeros(self.n_dynamic),
             "Dx": rng.normal(0, 1 / np.sqrt(f + k), (f + k, f)), "Dt": rng.normal(
                 0, 1 / np.sqrt(f + k), (f + k, f))}

        def sig(a):
            return 1 / (1 + anp.exp(-a))

        def loss(q):
            xin = Xs * (1 - M)
            e = anp.tanh(anp.dot(xin, q["We"]) + q["be"])
            zs_row = anp.dot(e, q["Ws"])
            zs = anp.dot(B, anp.dot(R, zs_row))  # run mean, broadcast back to its rows
            zd = anp.dot(e, q["Wd"])
            gs, gd = sig(q["gs"]), sig(q["gd"])
            lat = anp.concatenate([zs * gs, zd * gd], axis=1)
            rec = anp.dot(anp.concatenate([xin, lat], axis=1), q["Dx"])
            l_rec = anp.sum(M * (rec - Xs) ** 2) / max(M.sum(), 1.0)
            pred = anp.dot(anp.concatenate([Xs, lat], axis=1), q["Dt"])
            l_tmp = anp.mean((pred[has_next] - Xs[nxt[has_next]]) ** 2) if has_next.any() else 0.0
            l_st = anp.mean((anp.dot(H1, zs_row) - anp.dot(H2, zs_row)) ** 2)
            return (self.w_recovery * l_rec + self.w_temporal * l_tmp + self.w_static * l_st
                    + self.gate_sparsity * (anp.sum(gs) + anp.sum(gd)))

        self.params, hist = adam(loss, p, steps=self.steps, lr=self.lr)
        gates = self.gates()
        self.fit_info = {"n_rows": int(np.asarray(train_mask).sum()), "n_runs": int(n_runs),
                         "final_loss": hist[-1], "gates": gates,
                         "active": [k for k, g in gates.items() if g > self.gate_threshold]}
        return self

    def gates(self) -> dict[str, float]:
        s = 1 / (1 + np.exp(-self.params["gs"]))
        d = 1 / (1 + np.exp(-self.params["gd"]))
        return {**{f"{self.name}s{i}": float(v) for i, v in enumerate(s)},
                **{f"{self.name}d{i}": float(v) for i, v in enumerate(d)}}

    def latent_columns(self, obs: ObservationSet) -> dict[str, np.ndarray]:
        X = (np.column_stack([obs.columns[f] for f in self.features]) - self.mean_) / self.scale_
        e = np.tanh(X @ self.params["We"] + self.params["be"])
        zs_row = e @ self.params["Ws"]
        gids = obs.group_ids if obs.group_ids is not None else obs.sample_ids
        zs = np.zeros_like(zs_row)
        for g in np.unique(gids):
            m = gids == g
            zs[m] = zs_row[m].mean(0)
        zd = e @ self.params["Wd"]
        gates = self.gates()
        out = {}
        for i in range(self.n_static):
            k = f"{self.name}s{i}"
            if gates[k] > self.gate_threshold:
                out[k] = zs[:, i] * gates[k]
        for i in range(self.n_dynamic):
            k = f"{self.name}d{i}"
            if gates[k] > self.gate_threshold:
                out[k] = zd[:, i] * gates[k]
        return out

    def to_dict(self) -> dict:
        cfg = {k: getattr(self, k) for k in ("features", "n_static", "n_dynamic", "hidden",
                                             "mask_rate", "gate_threshold", "seed", "name")}
        return {"kind": "gated_encoder", "reconstructor_id": self.reconstructor_id, **cfg,
                "params": to_json(self.params), "mean": self.mean_.tolist(),
                "scale": self.scale_.tolist(), "fit_info": self.fit_info}

    @classmethod
    def from_dict(cls, d: dict) -> GatedStaticDynamicEncoder:
        cfg = {k: d[k] for k in ("features", "n_static", "n_dynamic", "hidden", "mask_rate",
                                 "gate_threshold", "seed", "name")}
        enc = cls(**cfg)
        enc.params = from_json(d["params"])
        enc.mean_, enc.scale_ = np.asarray(d["mean"]), np.asarray(d["scale"])
        enc.fit_info = d.get("fit_info", {})
        return enc
