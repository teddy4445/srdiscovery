"""Unscented Kalman filter reconstructor with a declared physics model.

Per trajectory, the augmented state (dynamic states + static parameters) is
filtered with RK4 propagation between samples. The filtered static parameter
(and any hidden dynamic state) become latent columns ``ukf_<name>``. These are
*physically identified* variables (named after the model state), unlike the
learned coordinates of the mixture/HMM/encoder reconstructors.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data.schema import ObservationSet
from .physics_models import PHYSICS_MODELS, PhysicsModel


def _rk4(f, x, u, dt):
    k1 = f(x, u)
    k2 = f(x + dt / 2 * k1, u)
    k3 = f(x + dt / 2 * k2, u)
    return x + dt * (k1 + 2 * k2 + 2 * k3 + f(x + dt * k3, u)) / 6


def _psd_sqrt(A: np.ndarray) -> np.ndarray:
    """Cholesky factor, falling back to a clipped eigen-decomposition when round-off
    makes the covariance indefinite (returned as the lower factor of ``V diag V^T``)."""
    A = (A + A.T) / 2
    try:
        return np.linalg.cholesky(A + 1e-12 * np.eye(len(A)))
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(A)
        return V * np.sqrt(np.clip(w, 1e-12 * max(1.0, float(np.max(np.abs(w)))), None))


def ukf_filter(model: PhysicsModel, t: np.ndarray, z: np.ndarray, u: dict, x0: np.ndarray,
               P0: np.ndarray, Q: np.ndarray, R: np.ndarray, alpha: float = 1e-1,
               beta: float = 2.0, kappa: float = 0.0, max_step: float | None = None
               ) -> tuple[np.ndarray, np.ndarray]:
    """``max_step``: RK4 sub-steps no longer than this between observations."""
    n = len(x0)
    lam = alpha ** 2 * (n + kappa) - n
    wm = np.full(2 * n + 1, 1 / (2 * (n + lam)))
    wc = wm.copy()
    wm[0] = lam / (n + lam)
    wc[0] = wm[0] + 1 - alpha ** 2 + beta
    x, P = x0.astype(float).copy(), P0.astype(float).copy()
    xs, Ps = [], []
    for k in range(len(t)):
        if k > 0:
            dt = t[k] - t[k - 1]
            S = _psd_sqrt((n + lam) * P)
            sig = np.vstack([x, x + S.T, x - S.T])
            nsub = max(1, int(np.ceil(dt / max_step))) if max_step else 1
            for _ in range(nsub):
                sig = np.array([_rk4(model.f, s, u, dt / nsub) for s in sig])
            x = wm @ sig
            d = sig - x
            P = (wc[:, None] * d).T @ d + Q
        S = _psd_sqrt((n + lam) * P)
        sig = np.vstack([x, x + S.T, x - S.T])
        Z = np.array([model.h(s) for s in sig])
        zm = wm @ Z
        dz, dx = Z - zm, sig - x
        Pzz = (wc[:, None] * dz).T @ dz + R
        Pxz = (wc[:, None] * dx).T @ dz
        K = Pxz @ np.linalg.inv(Pzz)
        x = x + K @ (z[k] - zm)
        P = P - K @ Pzz @ K.T
        P = (P + P.T) / 2
        xs.append(x.copy())
        Ps.append(np.diag(P).copy())
    return np.array(xs), np.array(Ps)


@dataclass
class UKFReconstructor:
    model: str = "damped_pendulum"
    model_options: dict = field(default_factory=dict)
    prior: dict = field(default_factory=dict)        # initial guesses for static parameters
    prior_std: dict = field(default_factory=dict)
    process_std: float = 1e-3
    measurement_std: float = 1e-2
    name: str = "ukf"
    reconstructor_id: str = "ukf/v1"
    requires: str = "ordered_trajectories"
    fit_info: dict = field(default_factory=dict)
    features: list = field(default_factory=list)

    def _model(self) -> PhysicsModel:
        from .physics_models import DeclaredPhysicsModel, is_declared_system

        if is_declared_system(self.model):
            return DeclaredPhysicsModel(self.model, **self.model_options)
        return PHYSICS_MODELS[self.model](**self.model_options)

    def fit(self, obs: ObservationSet, train_mask: np.ndarray):
        """The filter has no learned weights; ``fit`` records the training rows and
        sets the static-parameter prior to its training-free default if absent."""
        m = self._model()
        self.features = list(m.observed) + list(m.known_inputs)
        missing = [c for c in self.features if c not in obs.columns]
        if missing:
            raise KeyError(f"UKF model {self.model!r} needs observed columns {missing}")
        self.fit_info = {"n_rows": int(np.asarray(train_mask).sum()), "learned_parameters": 0,
                         "model": m.name, "hidden_estimated": [s for s in m.state
                                                               if s not in m.observed]}
        return self

    def latent_columns(self, obs: ObservationSet) -> dict[str, np.ndarray]:
        m = self._model()
        hidden = [s for s in m.state if s not in m.observed]
        out = {f"{self.name}_{s}": np.full(len(obs), np.nan) for s in hidden}
        out.update({f"{self.name}_{s}_std": np.full(len(obs), np.nan) for s in hidden})
        index = {sid: i for i, sid in enumerate(obs.sample_ids.tolist())}
        for tr in obs.trajectories(list(m.observed)):
            rows = np.array([index[s] for s in tr.sample_ids.tolist()])
            z = tr.matrix(list(m.observed))
            u = {k: float(obs.columns[k][rows[0]]) for k in m.known_inputs}
            dp = getattr(m, "default_prior", {})
            dps = getattr(m, "default_prior_std", {})
            x0 = np.array([z[0, m.observed.index(s)] if s in m.observed else
                           float(self.prior.get(s, dp.get(s, 1.0))) for s in m.state])
            p0 = np.array([self.measurement_std ** 2 if s in m.observed else
                           float(self.prior_std.get(s, dps.get(s, 1.0))) ** 2
                           for s in m.state])
            if hasattr(m, "spec"):  # declared systems: noise levels relative to channel scale
                zs = np.maximum(np.std(z, axis=0), 1e-6)
                Rm = np.diag((self.measurement_std * zs) ** 2)
                p0 = np.array([(self.measurement_std * zs[m.observed.index(s)]) ** 2
                               if s in m.observed else p0[i] for i, s in enumerate(m.state)])
                dscale = {d: float(np.std(z[:, m.observed.index(d)])) if d in m.observed
                          else float(np.max(np.std(z, axis=0))) for d in m.spec.dynamic}
                q = np.array([(self.process_std * dscale[s]) ** 2 if s not in m.static
                              else 1e-10 for s in m.state])
                step = float(np.min(np.diff(tr.t))) / 8 if len(tr.t) > 1 else None
            else:
                Rm = np.eye(len(m.observed)) * self.measurement_std ** 2
                q = np.array([self.process_std ** 2 if s not in m.static else 1e-10
                              for s in m.state])
                step = None
            xs, ps = ukf_filter(m, tr.t, z, u, x0, np.diag(p0), np.diag(q), Rm, max_step=step)
            for s in hidden:
                j = m.state.index(s)
                out[f"{self.name}_{s}"][rows] = xs[:, j]
                out[f"{self.name}_{s}_std"][rows] = np.sqrt(np.maximum(ps[:, j], 0))
        return {k: v for k, v in out.items() if not k.endswith("_std")}

    def to_dict(self) -> dict:
        return {"kind": "ukf", "reconstructor_id": self.reconstructor_id, "model": self.model,
                "model_options": self.model_options, "prior": self.prior,
                "prior_std": self.prior_std, "process_std": self.process_std,
                "measurement_std": self.measurement_std, "name": self.name,
                "features": self.features, "fit_info": self.fit_info}
