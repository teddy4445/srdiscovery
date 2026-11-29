"""The ten benchmark systems of the table-to-graph paper (Table 2) with distractors.

``graph_benchmark(system=...)`` wraps a base generator and adds the paper's distractor
inputs to every dataset: ``f1 = a sin(b t + c)``, ``f2 = a cos(b t + c)``,
``f3 = a t^2 + b t + c`` (``a ~ U[0.5, 2]``, ``b ~ U[0.1, 2]``, ``c ~ U[0, 2 pi]``, drawn
per run) and ``eta ~ N(0, 1)`` per observation. Tabular systems have no time axis; their
distractors use a pseudo-time ``tau = 10 i / n`` over the sample index.

Deviations from the paper, recorded in ``metadata["deviations"]``:

* integral laws are generated and searched in derivative form - capacitance
  ``dV/dt = i(t)/C`` and Beer-Lambert ``dI/dl = -kappa(l) I`` along the path ``l``
  (stored in the ``t`` column);
* the forced Duffing drive ``gamma cos(omega t)`` is exposed as the measured input ``F``
  (search for ``cos(omega t)`` with unknown ``omega`` is a separate problem);
* delay systems expose the teacher-forced lagged state ``x_lag`` (observed ``x`` at
  ``t - tau``, constant history ``x(0)``) as an input.
"""

from __future__ import annotations

import numpy as np

from srdiscovery.data.schema import ObservationSet, VariableSpec
from srdiscovery.expressions.parse import parse
from srdiscovery.systems.generators import (
    GeneratedData,
    _trajectory_obs,
    generate,
    register_generator,
)

DISTRACTORS = ("f1", "f2", "f3", "eta")

#: system -> (base generator, graph mode, target/state, base parameters)
GRAPH_SYSTEMS: dict[str, dict] = {
    "hooke": {"generator": "hooke_spring", "mode": "tabular", "target": "force",
              "parameters": {"n_samples": 400}},
    "stefan_boltzmann": {"generator": "stefan_boltzmann", "mode": "tabular", "target": "P",
                         "parameters": {"n_samples": 400}},
    "sho": {"generator": "simple_harmonic_oscillator", "mode": "trajectory", "target": "v",
            "parameters": {"n_trajectories": 20, "n_points": 101}},
    "duffing_forced": {"generator": "duffing_forced", "mode": "trajectory", "target": "v",
                       "parameters": {}},
    "heat": {"generator": "heat_1d", "mode": "pde", "target": "u", "parameters": {}},
    "burgers": {"generator": "burgers_1d", "mode": "pde", "target": "u", "parameters": {}},
    "capacitance": {"generator": "capacitance_integral", "mode": "trajectory", "target": "V",
                    "parameters": {}},
    "beer_lambert": {"generator": "beer_lambert_integral", "mode": "trajectory", "target": "I",
                     "parameters": {}},
    "delayed_logistic": {"generator": "delayed_logistic", "mode": "trajectory", "target": "x",
                         "parameters": {}},
    "mackey_glass": {"generator": "mackey_glass", "mode": "trajectory", "target": "x",
                     "parameters": {}},
}


@register_generator("duffing_forced")
def duffing_forced(*, seed: int, noise: float = 0.0, n_trajectories: int = 12,
                   n_points: int = 151, t_max: float = 15.0, delta: float = 0.2,
                   alpha: float = 1.0, beta: float = 0.5, gamma: float = 0.3,
                   omega: float = 1.2, dataset_id: str = "duffing_forced") -> GeneratedData:
    """Forced Duffing ``x'' = -delta v - alpha x - beta x^3 + F``, ``F = gamma cos(omega t)``."""
    from scipy.integrate import solve_ivp

    rng = np.random.default_rng(seed)
    t = np.linspace(0, t_max, n_points)
    runs = []
    for _ in range(n_trajectories):
        y0 = [rng.uniform(-1.5, 1.5), rng.uniform(-1, 1)]
        sol = solve_ivp(lambda tt, y: [y[1], -delta * y[1] - alpha * y[0] - beta * y[0] ** 3
                                       + gamma * np.cos(omega * tt)],
                        (0, t_max), y0, t_eval=t, rtol=1e-10, atol=1e-12)
        runs.append({"x": sol.y[0], "v": sol.y[1], "F": gamma * np.cos(omega * t)})
    obs = _trajectory_obs(dataset_id, t, runs, states=["x", "v", "F"],
                          units={"t": "s", "x": "m", "v": "m/s", "F": "m/s^2"}, seed=seed,
                          noise=noise, rng=rng, roles={"F": "input"})
    return GeneratedData(obs, {"x": parse("v"), "v": parse(
        f"-({delta!r} * v) - {alpha!r} * x - {beta!r} * cube(x) + F")},
        "analytic forced Duffing (drive exposed as input F)",
        {"gamma": gamma, "omega": omega})


@register_generator("capacitance_integral")
def capacitance_integral(*, seed: int, noise: float = 0.0, n_trajectories: int = 12,
                         n_points: int = 101, t_max: float = 5.0,
                         dataset_id: str = "capacitance_integral") -> GeneratedData:
    """``V_C = (1/C) int_0^t i dtau`` with ``i = i0 + i1 sin(w t)``; searched as
    ``dV/dt = i / C`` (exact integral)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, t_max, n_points)
    runs = []
    for _ in range(n_trajectories):
        i0, i1, w, C = (rng.uniform(0.5, 2), rng.uniform(0.2, 1), rng.uniform(0.5, 3),
                        rng.uniform(0.5, 2))
        i = i0 + i1 * np.sin(w * t)
        V = (i0 * t + i1 / w * (1 - np.cos(w * t))) / C
        runs.append({"V": V, "i": i, "C": C})
    obs = _trajectory_obs(dataset_id, t, runs, states=["V", "i"], statics=["C"],
                          units={"t": "s", "V": "V", "i": "A", "C": "F"}, seed=seed,
                          noise=noise, rng=rng, roles={"i": "input"})
    return GeneratedData(obs, {"V": parse("i / C")}, "analytic capacitor integral law", {})


@register_generator("beer_lambert_integral")
def beer_lambert_integral(*, seed: int, noise: float = 0.0, n_trajectories: int = 12,
                          n_points: int = 101, l_max: float = 2.0,
                          dataset_id: str = "beer_lambert_integral") -> GeneratedData:
    """``I(l) = I0 exp(-int_0^l kappa)`` with ``kappa = k0 + k1 sin(w l)``; searched as
    ``dI/dl = -kappa I``. The path coordinate ``l`` is stored in column ``t``."""
    rng = np.random.default_rng(seed)
    path = np.linspace(0, l_max, n_points)
    runs = []
    for _ in range(n_trajectories):
        I0, k0, k1, w = (rng.uniform(1, 10), rng.uniform(0.2, 1), rng.uniform(0.1, 0.5),
                         rng.uniform(1, 4))
        kappa = k0 + k1 * np.sin(w * path)
        tau = k0 * path + k1 / w * (1 - np.cos(w * path))
        runs.append({"I": I0 * np.exp(-tau), "kappa": kappa})
    obs = _trajectory_obs(dataset_id, path, runs, states=["I", "kappa"],
                          units={"t": "m", "I": "W/m^2", "kappa": "1/m"}, seed=seed,
                          noise=noise, rng=rng, roles={"kappa": "input"})
    return GeneratedData(obs, {"I": parse("-(kappa * I)")},
                         "analytic Beer-Lambert integral law", {})


def _lagged(obs: ObservationSet, state: str, tau: float) -> np.ndarray:
    out = np.empty(len(obs))
    t_all = obs.columns[obs.time]
    for g in np.unique(obs.group_ids):
        m = np.flatnonzero(obs.group_ids == g)
        m = m[np.argsort(t_all[m])]
        t, x = t_all[m], obs.columns[state][m]
        out[m] = np.interp(t - tau, t, x, left=x[0])
    return out


@register_generator("graph_benchmark")
def graph_benchmark(*, seed: int, noise: float = 0.0, system: str = "hooke",
                    distractors: bool = True, base_parameters: dict | None = None,
                    dataset_id: str | None = None) -> GeneratedData:
    """One Table-2 system with the paper's distractors (see the module docstring)."""
    if system not in GRAPH_SYSTEMS:
        raise KeyError(f"unknown graph system {system!r}; known: {sorted(GRAPH_SYSTEMS)}")
    info = GRAPH_SYSTEMS[system]
    params = {**info["parameters"], **dict(base_parameters or {})}
    gen = generate(info["generator"], seed=seed, noise=noise, **params)
    obs = gen.observations
    rng = np.random.default_rng([seed, 7919])
    cols = dict(obs.columns)
    variables = list(obs.variables)
    deviations = []
    target = info["target"]
    if info["mode"] == "tabular":
        tvals = 10.0 * np.arange(len(obs)) / len(obs)
        groups = np.zeros(len(obs), int)
    else:
        tvals = obs.columns[obs.time]
        groups = obs.group_ids
    if system in ("delayed_logistic", "mackey_glass"):
        cols["x_lag"] = _lagged(obs, "x", float(gen.metadata["tau"]))
        variables.append(VariableSpec("x_lag", "input", "teacher-forced x(t - tau)",
                                      units="1"))
        deviations.append("x_lag exposed as a teacher-forced input")
    if system == "capacitance":
        deviations.append("integral law searched in derivative form dV/dt = i/C")
    if system == "beer_lambert":
        deviations.append("integral law searched in derivative form dI/dl = -kappa I")
    if system == "duffing_forced":
        deviations.append("drive gamma cos(omega t) exposed as measured input F")
    if distractors:
        f = {k: np.empty(len(obs)) for k in DISTRACTORS}
        for g in np.unique(groups):
            m = groups == g
            a, b, c = rng.uniform(0.5, 2), rng.uniform(0.1, 2), rng.uniform(0, 2 * np.pi)
            tt = tvals[m]
            f["f1"][m] = a * np.sin(b * tt + c)
            f["f2"][m] = a * np.cos(b * tt + c)
            f["f3"][m] = a * tt ** 2 + b * tt + c
        f["eta"] = rng.normal(0, 1, len(obs))
        for k in DISTRACTORS:
            cols[k] = f[k]
            variables.append(VariableSpec(k, "input", f"distractor {k}", units="1"))
    from dataclasses import replace

    did = dataset_id or f"graph_{system}"
    new = replace(obs, variables=variables, columns=cols, dataset_id=did,
                  version=f"{obs.version}-distractors{int(distractors)}")
    states = [v.id for v in new.variables if v.role == "state"]
    features = [v.id for v in new.variables if v.role == "input"]
    if info["mode"] == "trajectory":
        features = [s for s in states if s != target] + features
    if info["mode"] == "pde":
        features = [k for k in DISTRACTORS if distractors and k in cols]
    meta = {**gen.metadata, "graph_mode": info["mode"], "graph_target": target,
            "graph_features": features, "system": system,
            "distractors": list(DISTRACTORS) if distractors else [],
            "deviations": deviations, "base_generator": info["generator"]}
    return GeneratedData(new, gen.reference, gen.reference_source, meta)
