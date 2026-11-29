"""Free fall, simple harmonic motion and damped wave from the original LLM-guided SR code\n(bilgesi/SR-LLM-Integration@main)."""

from __future__ import annotations

import numpy as np

from srdiscovery.data.schema import ObservationSet, VariableSpec
from srdiscovery.expressions.parse import parse
from srdiscovery.systems.generators import (
    GeneratedData,
    register_generator,
)

LLM_SR_REF = "bilgesi/SR-LLM-Integration@main (fetched 2026-11-29)"
_LLM_SR_SYSTEMS = {
    # name: (target, reference expression, ground-truth text used by the original)
    "ball_drop": ("v", "sqrt(2 * 9.81 * h)", "v(t) = sqrt(2 * g * h)"),
    "shm": ("x", "cos(sqrt(1 / m) * t)", "x(t) = A * cos(sqrt(k/m) * t + φ)"),
    "wave": ("E", "pexp(-(0.05 * t)) * cos(6.283185307179586 * t)",
             "E0 * exp(-α * t / 2) * cos(k * x - ω * t)"),
}


@register_generator("llm_sr_physics")
def llm_sr_physics(*, seed: int, noise: float = 0.01, system: str = "ball_drop",
                   n_samples: int = 500, dataset_id: str | None = None) -> GeneratedData:
    """Free fall, simple harmonic motion and damped wave from the original code.

    Five predictors for every system: mass ``m`` U(0.1, 10) kg, radius ``r`` U(0.01, 0.5)
    m, height ``h`` U(1, 100) m, drag ``air_res`` U(0, 1) kg/s and time ``t``
    U(0, sqrt(2h/g)) s. Targets (constants fixed in the original):

    * ``ball_drop``: ``v = sqrt(2 g h)`` (independent of t);
    * ``shm``: ``x = cos(sqrt(k/m) t + phi)`` with A = k = 1, phi = 0;
    * ``wave``: ``E = exp(-alpha t / 2) cos(k x - omega t)`` with alpha = 0.1, x = 0,
      omega = 2 pi (cos is even, so ``cos(-omega t) = cos(omega t)``).

    Noise: zero-mean Gaussian with std ``noise * std(target)`` (1% default). The paper text
    mentions ~50,000 samples per case; the original code generates 500 (default here).
    """
    if system not in _LLM_SR_SYSTEMS:
        raise ValueError(f"system must be one of {sorted(_LLM_SR_SYSTEMS)}")
    rng = np.random.default_rng(seed)
    g = 9.81
    m = rng.uniform(0.1, 10.0, n_samples)
    r = rng.uniform(0.01, 0.5, n_samples)
    h = rng.uniform(1.0, 100.0, n_samples)
    air = rng.uniform(0.0, 1.0, n_samples)
    t = rng.uniform(0.0, 1.0, n_samples) * np.sqrt(2 * h / g)
    if system == "ball_drop":
        y = np.sqrt(2 * g * h)
    elif system == "shm":
        y = np.cos(np.sqrt(1.0 / m) * t)
    else:
        y = np.exp(-0.1 * t / 2) * np.cos(-2 * np.pi * t)
    if noise > 0:
        y = y + rng.normal(0.0, noise * float(np.std(y)), n_samples)
    target, ref, gt_text = _LLM_SR_SYSTEMS[system]
    cols = {"m": m, "r": r, "h": h, "air_res": air, "t": t, target: y}
    units = {"m": "kg", "r": "m", "h": "m", "air_res": "kg/s", "t": "s",
             "v": "m/s", "x": "m", "E": "1"}
    desc = {"m": "mass", "r": "radius", "h": "drop height", "air_res": "linear drag coefficient",
            "t": "time", "v": "velocity", "x": "displacement", "E": "field magnitude"}
    obs = ObservationSet([VariableSpec(k, "target" if k == target else "input", desc[k],
                                       units=units[k]) for k in cols], cols,
                         np.array([f"s{i:04d}" for i in range(n_samples)]),
                         dataset_id=dataset_id or f"llm_sr_{system}",
                         version=f"seed{seed}-noise{noise:g}")
    return GeneratedData(obs, {target: parse(ref)}, f"LLM-guided SR {system} ({LLM_SR_REF})",
                         {"system": system, "original_ground_truth_text": gt_text,
                          "original": LLM_SR_REF,
                          "experiment_description":
                              f"Experiment description: simulate {system} dynamics with relevant "
                              "physical context.",
                          "column_descriptions": {k: f"{desc[k]} ({units[k]})" for k in cols}})


