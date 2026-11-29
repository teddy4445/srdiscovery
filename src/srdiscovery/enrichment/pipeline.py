"""CPU reference implementation of a physics-guided latent-diffusion enrichment pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import nn
from ..data.fields import FieldBatch

ARMS = ("real_only", "interpolation", "generative", "generative_physics", "generative_only",
        "generative_physics_only")
RETENTION_LEVELS = (2, 4, 8, 16)


def laplacian_2d(u: np.ndarray, dx: float) -> np.ndarray:
    """Five-point Laplacian over the last two axes, zero-flux (cell-centred Neumann)."""
    p = np.pad(u, [(0, 0)] * (u.ndim - 2) + [(1, 1), (1, 1)], mode="edge")
    return (p[..., 2:, 1:-1] + p[..., :-2, 1:-1] + p[..., 1:-1, 2:] + p[..., 1:-1, :-2]
            - 4.0 * p[..., 1:-1, 1:-1]) / dx ** 2


def _alaplacian(u, dx):
    import autograd.numpy as anp

    p = anp.concatenate([u[..., :1, :], u, u[..., -1:, :]], axis=-2)
    p = anp.concatenate([p[..., :, :1], p, p[..., :, -1:]], axis=-1)
    return (p[..., 2:, 1:-1] + p[..., :-2, 1:-1] + p[..., 1:-1, 2:] + p[..., 1:-1, :-2]
            - 4.0 * p[..., 1:-1, 1:-1]) / dx ** 2


# ----------------------------------------------------------------------------- retention
@dataclass(frozen=True)
class FrameRetention:
    """Keep ``n_frames`` measured frames per sequence (first and last always kept)."""

    n_frames: int
    seed: int = 0

    def select(self, n_time: int, run_id: str) -> np.ndarray:
        from .._seeding import derive_seed

        if not 2 <= self.n_frames <= n_time:
            raise ValueError(f"n_frames must be in [2, {n_time}]")
        rng = np.random.default_rng(derive_seed(self.seed, "retain", run_id, self.n_frames))
        inner = rng.choice(np.arange(1, n_time - 1), self.n_frames - 2, replace=False)
        keep = np.zeros(n_time, bool)
        keep[[0, n_time - 1]] = True
        keep[inner] = True
        return keep

    def apply(self, batch: FieldBatch) -> FieldBatch:
        obs = np.stack([self.select(len(batch.times), r) for r in batch.run_ids])
        data = batch.data.copy()
        data[np.broadcast_to(~obs[:, None, :, None, None], data.shape)] = np.nan
        return FieldBatch(data, batch.channels, batch.times, batch.run_ids, obs)


# ----------------------------------------------------------------------------- encoder
@dataclass
class PCALatent:
    """Linear frame autoencoder: PCA on library frames, latent scaled to unit std."""

    n_components: int = 8
    mean: np.ndarray | None = None
    components: np.ndarray | None = None
    scale: np.ndarray | None = None
    shape: tuple[int, int] = (0, 0)

    def fit(self, frames: np.ndarray) -> PCALatent:
        """``frames``: ``[N, H, W]`` or multi-channel ``[N, C, H, W]``."""
        X = frames.reshape(len(frames), -1)
        self.shape = tuple(frames.shape[1:])
        self.mean = X.mean(0)
        _, _, vt = np.linalg.svd(X - self.mean, full_matrices=False)
        self.components = vt[: self.n_components]
        z = (X - self.mean) @ self.components.T
        self.scale = z.std(0) + 1e-12
        return self

    def encode(self, frames: np.ndarray) -> np.ndarray:
        X = frames.reshape(len(frames), -1)
        return ((X - self.mean) @ self.components.T) / self.scale

    def decode(self, z: np.ndarray) -> np.ndarray:
        X = (z * self.scale) @ self.components + self.mean
        return X.reshape((len(z),) + self.shape)

    def to_dict(self) -> dict:
        return {"kind": "pca_latent", "n_components": self.n_components, "shape": list(self.shape),
                "mean": self.mean.tolist(), "components": self.components.tolist(),
                "scale": self.scale.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> PCALatent:
        return cls(d["n_components"], np.asarray(d["mean"]), np.asarray(d["components"]),
                   np.asarray(d["scale"]), tuple(d["shape"]))


# ----------------------------------------------------------------------------- denoiser
SIGMA_MIN, SIGMA_MAX, SIGMA_DATA, RHO = 0.02, 10.0, 1.0, 7.0


def edm_sigmas(n_steps: int, sigma_min: float = SIGMA_MIN, sigma_max: float = SIGMA_MAX,
               rho: float = RHO) -> np.ndarray:
    """Karras et al. (2022) sampling schedule, descending, with a final 0."""
    i = np.arange(n_steps)
    s = (sigma_max ** (1 / rho) + i / max(n_steps - 1, 1)
         * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    return np.append(s, 0.0)


@dataclass
class LatentDenoiser:
    """Conditional EDM denoiser ``D(z; sigma, cond)`` with an MLP ``F``.

    ``cond = [z_prev, z_next, alpha, gap]`` (neighbouring measured latents, fractional
    position and gap length). Trained on library triples with
    ``ln sigma ~ N(-1.2, 1.2)`` and EDM loss weighting.
    """

    latent_dim: int
    hidden: int = 64
    steps: int = 400
    lr: float = 3e-3
    seed: int = 0
    params: dict = field(default_factory=dict)
    history: list = field(default_factory=list)

    @property
    def cond_dim(self) -> int:
        return 2 * self.latent_dim + 2

    def _D(self, p, z, sigma, cond):
        import autograd.numpy as anp

        s2 = sigma ** 2 + SIGMA_DATA ** 2
        c_skip = SIGMA_DATA ** 2 / s2
        c_out = sigma * SIGMA_DATA / anp.sqrt(s2)
        c_in = 1.0 / anp.sqrt(s2)
        c_noise = anp.log(sigma) / 4.0
        h = anp.concatenate([c_in * z, c_noise, cond], axis=1)
        return c_skip * z + c_out * nn.mlp(p, h, 3)

    def fit(self, z_target: np.ndarray, cond: np.ndarray) -> LatentDenoiser:
        import autograd.numpy as anp

        rng = np.random.default_rng(self.seed)
        d = self.latent_dim
        self.params = nn.init_dense(rng, [d + 1 + self.cond_dim, self.hidden, self.hidden, d])
        n = len(z_target)

        def loss(p):
            sig = np.exp(rng.normal(-1.2, 1.2, (n, 1)))
            eps = rng.normal(size=z_target.shape)
            w = (sig ** 2 + SIGMA_DATA ** 2) / (sig * SIGMA_DATA) ** 2
            out = self._D(p, z_target + sig * eps, sig, cond)
            return anp.mean(w * (out - z_target) ** 2)

        self.params, self.history = nn.adam(loss, self.params, steps=self.steps, lr=self.lr)
        return self

    def denoise(self, z: np.ndarray, sigma: float, cond: np.ndarray) -> np.ndarray:
        return np.asarray(self._D(self.params, z, np.full((len(z), 1), sigma), cond))

    def to_dict(self) -> dict:
        return {"kind": "latent_denoiser", "latent_dim": self.latent_dim, "hidden": self.hidden,
                "steps": self.steps, "lr": self.lr, "seed": self.seed,
                "params": nn.to_json(self.params), "final_loss": self.history[-1]
                if self.history else None}

    @classmethod
    def from_dict(cls, d: dict) -> LatentDenoiser:
        return cls(d["latent_dim"], d["hidden"], d["steps"], d["lr"], d["seed"],
                   nn.from_json(d["params"]))


def heun_sample(denoiser: LatentDenoiser, cond: np.ndarray, *, n_steps: int = 18,
                seed: int = 0) -> np.ndarray:
    """EDM Algorithm 1 (deterministic Heun, 2nd-order correction except on the last step)."""
    rng = np.random.default_rng(seed)
    sig = edm_sigmas(n_steps)
    x = rng.normal(size=(len(cond), denoiser.latent_dim)) * sig[0]
    for i in range(n_steps):
        s, s_next = sig[i], sig[i + 1]
        d = (x - denoiser.denoise(x, s, cond)) / s
        x_next = x + (s_next - s) * d
        if s_next > 0:
            d2 = (x_next - denoiser.denoise(x_next, s_next, cond)) / s_next
            x_next = x + (s_next - s) * 0.5 * (d + d2)
        x = x_next
    return x


# ----------------------------------------------------------------------------- corrector
@dataclass
class PhysicsResidualCorrector:
    """Reduce the heat-equation residual of generated frames.

    Minimises ``||R||^2 + anchor * ||G - G0||^2`` over generated frames only, where
    ``R_t = (u_{t+1} - u_{t-1}) / (t_{t+1} - t_{t-1}) - kappa * lap(u_t)``; ``kappa`` is
    re-estimated by least squares between rounds (or fixed if given). Measured frames
    are never modified. Deviation: optimisation-based, not a trained corrector network.
    """

    dx: float
    anchor: float = 0.1
    rounds: int = 3
    steps: int = 60
    lr: float = 0.02
    kappa: float | None = None
    fitted_kappa: list = field(default_factory=list)

    @staticmethod
    def estimate_kappa(seq: np.ndarray, t: np.ndarray, dx: float) -> float:
        ut = (seq[2:] - seq[:-2]) / (t[2:] - t[:-2])[:, None, None]
        lap = laplacian_2d(seq[1:-1], dx)
        return float(np.sum(ut * lap) / max(np.sum(lap * lap), 1e-30))

    def correct(self, seq: np.ndarray, t: np.ndarray, observed: np.ndarray) -> np.ndarray:
        import autograd.numpy as anp

        gen_idx = np.flatnonzero(~observed)
        if len(gen_idx) == 0:
            return seq.copy()
        seq = seq.copy()
        g0 = seq[gen_idx].copy()
        scale = float(np.std(seq)) or 1.0
        dt2 = (t[2:] - t[:-2])[:, None, None]
        sel = np.zeros((len(gen_idx), len(t)))
        sel[np.arange(len(gen_idx)), gen_idx] = 1.0
        base = seq.copy()
        base[gen_idx] = 0.0
        for _ in range(self.rounds):
            kappa = self.kappa if self.kappa is not None else self.estimate_kappa(seq, t, self.dx)
            self.fitted_kappa.append(kappa)

            def loss(p, kappa=kappa):
                full = base + anp.tensordot(sel.T, p["g"], axes=1)
                r = (full[2:] - full[:-2]) / dt2 - kappa * _alaplacian(full[1:-1], self.dx)
                return (anp.mean(r ** 2) / scale ** 2 * self.dx ** 2
                        + self.anchor * anp.mean((p["g"] - g0) ** 2) / scale ** 2)

            out, _ = nn.adam(loss, {"g": seq[gen_idx].copy()}, steps=self.steps, lr=self.lr * scale)
            seq[gen_idx] = out["g"]
        return seq


# ----------------------------------------------------------------------------- pipeline
def _triples(n_time: int, rng: np.random.Generator, n: int) -> np.ndarray:
    out = []
    while len(out) < n:
        a, b, c = np.sort(rng.choice(n_time, 3, replace=False))
        out.append((a, b, c))
    return np.asarray(out)


def _lerp(cond, d):
    alpha = cond[:, 2 * d:2 * d + 1]
    return (1 - alpha) * cond[:, :d] + alpha * cond[:, d:2 * d]


def _cond(za, zc, ta, tb, tc, t_span):
    alpha = ((tb - ta) / (tc - ta))[:, None]
    gap = ((tc - ta) / t_span)[:, None]
    return np.concatenate([za, zc, alpha, gap], axis=1)


@dataclass
class EnrichmentPipeline:
    """Fitted encoder + denoiser (+ corrector settings); JSON-checkpointable per stage.

    ``channels`` are the generated channels' indices in the library ``FieldBatch``; with
    more than one channel each is scaled by its library standard deviation
    (``channel_scale``) before the joint encoder. ``corrector_model`` holds the trained
    latent residual corrector (ridge map fitted on cached decoded library completions)."""

    dx: float
    times: np.ndarray
    encoder: PCALatent
    denoiser: LatentDenoiser
    corrector: dict = field(default_factory=dict)
    n_sampler_steps: int = 18
    channels: tuple = (0,)
    channel_scale: tuple | None = None
    corrector_model: dict = field(default_factory=dict)
    anchor: str = "none"

    @classmethod
    def fit(cls, library: FieldBatch, *, dx: float, n_components: int = 8, hidden: int = 64,
            steps: int = 800, lr: float = 3e-3, n_triples: int = 3000, seed: int = 0,
            n_sampler_steps: int = 18, corrector: dict | None = None,
            channels: tuple | list = (0,), trained_corrector: dict | None = None,
            anchor: str = "none") -> EnrichmentPipeline:
        """``anchor="interpolation"``: the denoiser generates the latent residual about
        the linear interpolation of the neighbouring measured latents (conditioning
        unchanged); ``"none"`` generates the latent itself."""
        if anchor not in ("none", "interpolation"):
            raise ValueError("anchor must be 'none' or 'interpolation'")
        if not library.observed.all():
            raise ValueError("generator library must be fully observed")
        channels = tuple(int(c) for c in channels)
        if len(channels) == 1:
            u = library.data[:, channels[0]]  # [run, time, h, w]
            scale = None
        else:
            u = np.moveaxis(library.data[:, list(channels)], 1, 2)  # [run, time, c, h, w]
            scale = tuple(float(np.std(u[:, :, j])) or 1.0 for j in range(len(channels)))
            u = u / np.asarray(scale)[None, None, :, None, None]
        frames = u.reshape(-1, *u.shape[2:])
        enc = PCALatent(n_components).fit(frames)
        z = enc.encode(frames).reshape(u.shape[0], u.shape[1], -1)
        rng = np.random.default_rng(seed)
        t = np.asarray(library.times, float)
        runs = rng.integers(0, u.shape[0], n_triples)
        tri = _triples(len(t), rng, n_triples)
        za, zb, zc = (z[runs, tri[:, i]] for i in range(3))
        cond = _cond(za, zc, t[tri[:, 0]], t[tri[:, 1]], t[tri[:, 2]], t[-1] - t[0])
        target = zb - _lerp(cond, n_components) if anchor == "interpolation" else zb
        den = LatentDenoiser(n_components, hidden, steps, lr, seed).fit(target, cond)
        pipe = cls(dx, t, enc, den, dict(corrector or {}), n_sampler_steps, channels, scale,
                   anchor=anchor)
        if trained_corrector is not None:
            pipe.corrector_model = pipe._fit_corrector(u, seed=seed, **dict(trained_corrector))
        return pipe

    def _fit_corrector(self, u_scaled: np.ndarray, *, seed: int = 0,
                       retained: tuple = (2, 4, 8), max_runs: int = 64,
                       ridge: float = 1e-2) -> dict:
        """Trained residual corrector (Algorithm 1, stage 3, CPU form): complete library
        sequences from random sparse retentions with the LDM, cache the decoded latents
        of the generated frames, and fit a ridge map ``[z_gen, alpha, gap, 1] -> z_true -
        z_gen``. Deviation: a linear latent-space corrector, not a 3-D residual network."""
        rng = np.random.default_rng([seed, 4242])
        X, Y = [], []
        runs = rng.permutation(len(u_scaled))[:max_runs]
        nt = len(self.times)
        for r in runs:
            for n_keep in retained:
                if n_keep > nt - 1:
                    continue
                keep = np.zeros(nt, bool)
                keep[[0, nt - 1]] = True
                keep[rng.choice(np.arange(1, nt - 1), n_keep - 2, replace=False)] = True
                z_gen, feats, gen = self._sample_latents(u_scaled[r], keep,
                                                         seed=int(rng.integers(1 << 30)))
                z_true = self.encoder.encode(u_scaled[r][gen])
                X.append(np.hstack([z_gen, feats, np.ones((len(gen), 1))]))
                Y.append(z_true - z_gen)
        X, Y = np.vstack(X), np.vstack(Y)
        lam = ridge * np.trace(X.T @ X) / X.shape[1]
        W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
        before = float(np.mean(Y ** 2))
        after = float(np.mean((Y - X @ W) ** 2))
        return {"kind": "ridge_latent_residual", "W": W.tolist(), "n_pairs": len(X),
                "train_mse_before": before, "train_mse_after": after, "ridge": ridge}

    def _sample_latents(self, seq: np.ndarray, observed: np.ndarray, *, seed: int = 0):
        obs_idx = np.flatnonzero(observed)
        gen = np.flatnonzero(~observed)
        prev = obs_idx[np.searchsorted(obs_idx, gen) - 1]
        nxt = obs_idx[np.searchsorted(obs_idx, gen)]
        z_obs = dict(zip(obs_idx.tolist(), self.encoder.encode(seq[obs_idx])))
        t = self.times
        cond = _cond(np.stack([z_obs[i] for i in prev]), np.stack([z_obs[i] for i in nxt]),
                     t[prev], t[gen], t[nxt], t[-1] - t[0])
        z = heun_sample(self.denoiser, cond, n_steps=self.n_sampler_steps, seed=seed)
        if self.anchor == "interpolation":
            z = z + _lerp(cond, self.encoder.n_components)
        return z, cond[:, -2:], gen

    def generate(self, seq: np.ndarray, observed: np.ndarray, *, seed: int = 0,
                 corrected: bool = False) -> np.ndarray:
        """Fill unobserved frames of one ``[time, h, w]`` (or ``[time, c, h, w]``)
        sequence in physical units; measured frames kept. ``corrected`` applies the
        trained latent corrector (if fitted)."""
        out = seq.copy()
        if not (~observed).any():
            return out
        sc = None if self.channel_scale is None else np.asarray(self.channel_scale)[
            None, :, None, None]
        work = seq if sc is None else seq / sc
        z, feats, gen = self._sample_latents(work, observed, seed=seed)
        if corrected and self.corrector_model:
            W = np.asarray(self.corrector_model["W"])
            z = z + np.hstack([z, feats, np.ones((len(z), 1))]) @ W
        if self.anchor == "interpolation":
            # pixel-space anchor: measured-frame linear interpolation plus the decoded
            # latent deviation from the interpolated latent (the encoder's projection
            # error of the measured frames cancels)
            oi = np.flatnonzero(observed)
            t = self.times
            flat = work[oi].reshape(len(oi), -1)
            lin = np.stack([np.interp(t[gen], t[oi], flat[:, k]) for k in range(flat.shape[1])],
                           1)
            z_lin = self.encoder.encode(lin.reshape((len(gen),) + work.shape[1:]))
            dz = (z - z_lin) * self.encoder.scale
            dec = (lin + dz @ self.encoder.components).reshape((len(gen),) + work.shape[1:])
        else:
            dec = self.encoder.decode(z)
        out[gen] = dec if sc is None else dec * sc
        return out

    def save(self, directory: str | Path) -> dict:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        files = {"encoder": self.encoder.to_dict(), "denoiser": self.denoiser.to_dict(),
                 "pipeline": {"dx": self.dx, "times": self.times.tolist(),
                              "corrector": self.corrector,
                              "n_sampler_steps": self.n_sampler_steps,
                              "channels": list(self.channels),
                              "channel_scale": None if self.channel_scale is None
                              else list(self.channel_scale), "anchor": self.anchor},
                 "corrector": self.corrector_model}
        for name, payload in files.items():
            (d / f"stage_{name}.json").write_text(json.dumps(payload, sort_keys=True))
        return {k: str(d / f"stage_{k}.json") for k in files}

    @classmethod
    def load(cls, directory: str | Path) -> EnrichmentPipeline:
        d = Path(directory)
        enc = PCALatent.from_dict(json.loads((d / "stage_encoder.json").read_text()))
        den = LatentDenoiser.from_dict(json.loads((d / "stage_denoiser.json").read_text()))
        p = json.loads((d / "stage_pipeline.json").read_text())
        cm = d / "stage_corrector.json"
        return cls(p["dx"], np.asarray(p["times"]), enc, den, p["corrector"],
                   p["n_sampler_steps"], tuple(p.get("channels", (0,))),
                   None if p.get("channel_scale") is None else tuple(p["channel_scale"]),
                   json.loads(cm.read_text()) if cm.is_file() else {}, p.get("anchor", "none"))


def enrich(pipeline: EnrichmentPipeline | None, sparse: FieldBatch, arm: str, *,
           seed: int = 0) -> tuple[FieldBatch, dict]:
    """Complete ``sparse`` according to ``arm``. Returns the completed batch (``observed``
    marks measured frames; every other frame is synthetic) and diagnostics."""
    from .._seeding import derive_seed

    if arm not in ARMS:
        raise ValueError(f"unknown enrichment arm {arm!r}; choose from {ARMS}")
    data = sparse.data.copy()
    t = np.asarray(sparse.times, float)
    info: dict = {"arm": arm, "fitted_kappa": []}
    if arm == "real_only":
        return FieldBatch(data, sparse.channels, sparse.times, sparse.run_ids,
                          sparse.observed), info
    for r, rid in enumerate(sparse.run_ids):
        seq, ob = data[r, 0], sparse.observed[r]
        if arm == "interpolation":
            oi = np.flatnonzero(ob)
            flat = seq[oi].reshape(len(oi), -1)
            filled = np.stack([np.interp(t, t[oi], flat[:, k]) for k in range(flat.shape[1])], 1)
            new = seq.copy()
            new[~ob] = filled.reshape(len(t), *seq.shape[1:])[~ob]
        else:
            if pipeline is None:
                raise ValueError(f"arm {arm!r} needs a fitted EnrichmentPipeline")
            new = pipeline.generate(seq, ob, seed=derive_seed(seed, "sample", rid))
            if arm.startswith("generative_physics"):
                corr = PhysicsResidualCorrector(pipeline.dx, **pipeline.corrector)
                new = corr.correct(new, t, ob)
                info["fitted_kappa"].append(corr.fitted_kappa[-1])
        new[ob] = seq[ob]  # measured samples are preserved bit-for-bit
        data[r, 0] = new
    return FieldBatch(data, sparse.channels, sparse.times, sparse.run_ids, sparse.observed), info
