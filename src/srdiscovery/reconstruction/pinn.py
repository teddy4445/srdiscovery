"""Physics-informed network reconstructor (per trajectory, autograd).

For each trajectory a small network ``theta(t)`` and the run's static
parameter (e.g. pendulum length ``L``) are fitted jointly to the observed
states and to the declared ODE residual at collocation points. Outputs are
the identified static parameter per run (``pinn_<name>``). Training uses only
the trajectory's own observed signals; no cross-run fitting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data.schema import ObservationSet


@dataclass
class PINNReconstructor:
    model: str = "damped_pendulum"
    hidden: int = 16
    steps: int = 300
    lr: float = 0.02
    physics_weight: float = 1.0
    g: float = 9.81
    seed: int = 0
    name: str = "pinn"
    reconstructor_id: str = "pinn/v1"
    requires: str = "ordered_trajectories"
    fit_info: dict = field(default_factory=dict)
    features: list = field(default_factory=lambda: ["theta", "c"])
    model_options: dict = field(default_factory=dict)
    layers: int = 2

    def fit(self, obs: ObservationSet, train_mask: np.ndarray):
        from .physics_models import DeclaredPhysicsModel, is_declared_system

        if is_declared_system(self.model):
            m = DeclaredPhysicsModel(self.model, **self.model_options)
            self.features = list(m.observed) + list(m.known_inputs)
            self.fit_info = {"n_rows": int(np.asarray(train_mask).sum()),
                             "per_trajectory": True, "learned_globally": 0,
                             "hidden_estimated": [x for x in m.state if x not in m.observed]}
            return self
        if self.model != "damped_pendulum":
            raise ValueError(f"unknown PINN model {self.model!r}")
        self.fit_info = {"n_rows": int(np.asarray(train_mask).sum()), "per_trajectory": True,
                         "learned_globally": 0}
        return self

    def _fit_one(self, t: np.ndarray, th: np.ndarray, c: float, seed: int) -> float:
        import autograd.numpy as anp
        from autograd import elementwise_grad

        from ..nn import adam

        rng = np.random.default_rng(seed)
        ts = (t - t[0]) / (t[-1] - t[0])
        T = t[-1] - t[0]
        p = {"W0": rng.normal(0, 1, (1, self.hidden)), "b0": rng.normal(0, 1, self.hidden),
             "W1": rng.normal(0, 1 / np.sqrt(self.hidden), (self.hidden, self.hidden)),
             "b1": np.zeros(self.hidden), "W2": rng.normal(0, 1 / np.sqrt(self.hidden),
                                                           (self.hidden, 1)),
             "b2": np.zeros(1), "logL": np.array([0.0])}
        scale = float(np.std(th)) or 1.0

        def net(q, s):
            h = anp.tanh(anp.dot(s[:, None], q["W0"]) + q["b0"])
            h = anp.tanh(anp.dot(h, q["W1"]) + q["b1"])
            return (anp.dot(h, q["W2"]) + q["b2"])[:, 0] * scale

        def loss(q):
            f = lambda s: net(q, s)  # noqa: E731
            d1 = elementwise_grad(f)
            d2 = elementwise_grad(d1)
            th_hat = f(ts)
            ths, w, a = th_hat, d1(ts) / T, d2(ts) / T ** 2
            L = anp.exp(q["logL"][0])
            res = a + (self.g / L) * anp.sin(ths) + c * w
            return anp.mean((th_hat - th) ** 2) / scale ** 2 + self.physics_weight * anp.mean(
                res ** 2) / (self.g ** 2)

        p, _ = adam(loss, p, steps=self.steps, lr=self.lr)
        return float(np.exp(p["logL"][0]))

    def _fit_system(self, m, t, Z, u, seed):
        """Generic PINN: a tanh network maps scaled time to every dynamic state; hidden
        static parameters are learnable (log scale); loss = observed-state misfit +
        ``physics_weight`` x scaled ODE residual at the observation times."""
        import autograd.numpy as anp
        from autograd import elementwise_grad

        from ..nn import adam

        spec = m.spec
        rng = np.random.default_rng(seed)
        T = float(t[-1] - t[0]) or 1.0
        ts = (t - t[0]) / T
        nd = len(spec.dynamic)
        obs_idx = [spec.dynamic.index(o) for o in m.observed]
        zs = np.maximum(np.std(Z, axis=0), 1e-6)
        zm = Z.mean(0)
        scale = np.ones(nd) * float(np.max(zs))
        mean = np.zeros(nd)
        for j, i in enumerate(obs_idx):
            scale[i], mean[i] = zs[j], zm[j]
        H = self.hidden
        p = {"W0": rng.normal(0, 1, (1, H)), "b0": rng.normal(0, 1, H),
             "Wo": rng.normal(0, 1 / np.sqrt(H), (H, nd)), "bo": np.zeros(nd)}
        for li in range(self.layers - 1):
            p[f"W{li + 1}"] = rng.normal(0, 1 / np.sqrt(H), (H, H))
            p[f"b{li + 1}"] = np.zeros(H)
        for s_ in m.static:
            p[f"log_{s_}"] = np.array([np.log(np.mean(spec.ranges[s_]))])

        def net(q, x):
            h = anp.tanh(anp.dot(x[:, None], q["W0"]) + q["b0"])
            for li in range(self.layers - 1):
                h = anp.tanh(anp.dot(h, q[f"W{li + 1}"]) + q[f"b{li + 1}"])
            return (anp.dot(h, q["Wo"]) + q["bo"]) * scale + mean

        def loss(q):
            Y = net(q, ts)
            dY = [elementwise_grad(lambda x, j=j: net(q, x)[:, j])(ts) / T for j in range(nd)]
            d = {k: Y[:, j] for j, k in enumerate(spec.dynamic)}
            st = {k: (anp.exp(q[f"log_{k}"][0]) if k in m.static else u[k])
                  for k in spec.static}
            f = spec.rhs(anp, d, st)
            fit = sum(anp.mean(((Y[:, i] - Z[:, j]) / zs[j]) ** 2)
                      for j, i in enumerate(obs_idx))
            res = sum(anp.mean(((dY[j] - f[j]) * T / scale[j]) ** 2) for j in range(nd))
            return fit + self.physics_weight * res / nd

        p, hist = adam(loss, p, steps=self.steps, lr=self.lr)
        Y = net(p, ts)
        out = {k: Y[:, spec.dynamic.index(k)] for k in spec.dynamic if k not in m.observed}
        out.update({k: np.full(len(t), float(np.exp(p[f"log_{k}"][0]))) for k in m.static})
        return out

    def latent_columns(self, obs: ObservationSet) -> dict[str, np.ndarray]:
        from .physics_models import DeclaredPhysicsModel, is_declared_system

        if is_declared_system(self.model):
            m = DeclaredPhysicsModel(self.model, **self.model_options)
            hidden = [x for x in m.state if x not in m.observed]
            res = {f"{self.name}_{h}": np.full(len(obs), np.nan) for h in hidden}
            index = {sid: i for i, sid in enumerate(obs.sample_ids.tolist())}
            for k, tr in enumerate(obs.trajectories(list(m.observed))):
                rows = np.array([index[s_] for s_ in tr.sample_ids.tolist()])
                u = {c: float(obs.columns[c][rows[0]]) for c in m.known_inputs}
                est = self._fit_system(m, tr.t, tr.matrix(list(m.observed)), u, self.seed + k)
                for h in hidden:
                    res[f"{self.name}_{h}"][rows] = est[h]
            return res
        out = np.full(len(obs), np.nan)
        index = {sid: i for i, sid in enumerate(obs.sample_ids.tolist())}
        for k, tr in enumerate(obs.trajectories(["theta"])):
            rows = np.array([index[s] for s in tr.sample_ids.tolist()])
            out[rows] = self._fit_one(tr.t, tr.states["theta"], float(obs.columns["c"][rows[0]]),
                                      self.seed + k)
        return {f"{self.name}_L": out}

    def to_dict(self) -> dict:
        return {"kind": "pinn", "reconstructor_id": self.reconstructor_id, "model": self.model,
                "hidden": self.hidden, "steps": self.steps, "lr": self.lr,
                "physics_weight": self.physics_weight, "g": self.g, "seed": self.seed,
                "name": self.name, "features": self.features, "fit_info": self.fit_info,
                "model_options": self.model_options, "layers": self.layers}
