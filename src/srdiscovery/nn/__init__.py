"""Tiny autodiff building blocks (HIPS ``autograd``) for CPU reference models.

These are reference implementations for smoke-scale studies (graph
autoencoder, gated latent encoder, diffusion denoiser). They are deterministic
for a seed and serialise to JSON-compatible arrays. Large models belong
behind a torch extra.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def adam(loss: Callable, params: dict, *, steps: int, lr: float = 1e-2,
         callback: Callable | None = None) -> tuple[dict, list[float]]:
    """Full-batch Adam on a dict of arrays; returns (params, loss history)."""
    from autograd import value_and_grad

    vg = value_and_grad(loss)
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v2 = {k: np.zeros_like(v) for k, v in params.items()}
    hist = []
    for t in range(1, steps + 1):
        val, g = vg(params)
        hist.append(float(val))
        for k in params:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2
            params[k] = params[k] - lr * (m[k] / (1 - 0.9 ** t)) / (
                np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)
        if callback:
            callback(t, params)
    return params, hist


def init_dense(rng: np.random.Generator, sizes: list[int], prefix: str = "") -> dict:
    p = {}
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        p[f"{prefix}W{i}"] = rng.normal(0, np.sqrt(1.0 / a), (a, b))
        p[f"{prefix}b{i}"] = np.zeros(b)
    return p


def mlp(params: dict, x, n_layers: int, prefix: str = "", act=None):
    import autograd.numpy as anp

    act = act or anp.tanh
    h = x
    for i in range(n_layers):
        h = anp.dot(h, params[f"{prefix}W{i}"]) + params[f"{prefix}b{i}"]
        if i < n_layers - 1:
            h = act(h)
    return h


def to_json(params: dict) -> dict:
    return {k: np.asarray(v).tolist() for k, v in params.items()}


def from_json(d: dict) -> dict:
    return {k: np.asarray(v, dtype=float) for k, v in d.items()}
