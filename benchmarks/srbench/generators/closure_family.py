"""Settling particle in a two-layer fluid with a delayed damped-oscillatory closure\n(particle-interface closure paper's synthetic family)."""

from __future__ import annotations

import numpy as np

from srdiscovery.data.schema import ObservationSet, VariableSpec
from srdiscovery.expressions.parse import parse
from srdiscovery.systems.generators import (
    GeneratedData,
    _trajectory_obs,
    register_generator,
)


def particle_rhs(t, state, p):
    """Settling particle in a two-layer fluid with a delayed damped-oscillatory closure.

    ``dV/dt = g'(y) - k(y) V + F_S(tau)``, ``tau = max(0, t - t0)``,
    ``F_S = -A exp(-tau / T) cos(w tau)`` (y and V positive downward).
    """
    from srdiscovery.dynamics.events import density_profile

    y, v = state
    rho = density_profile(np.array([y]), p["rho1"], p["rho2"], p["href"], p["h"])[0]
    frac = (rho - p["rho1"]) / (p["rho2"] - p["rho1"])
    gprime = p["g"] * (p["rho_p"] - rho) / p["rho_p"]
    k = p["k1"] + (p["k2"] - p["k1"]) * frac
    tau = max(0.0, t - p["t_entry"]) if p.get("t_entry") is not None else 0.0
    fs = -p["A"] * np.exp(-tau / p["T"]) * np.cos(p["w"] * tau) if tau > 0 else 0.0
    return [v, gprime - k * v + fs]


PARTICLE_CLASS_PARAMS = {
    "minimum": {"A": 1.0, "T": 0.35, "w": 2.0},
    "bouncing": {"A": 1.6, "T": 0.5, "w": 2.0},
    "no_minimum": {"A": 0.0, "T": 1.0, "w": 0.0},
}


def simulate_particle(params: dict, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Integrate the particle model; the closure activates at the first entry
    into the interface interval (found with an event function)."""
    from scipy.integrate import solve_ivp

    p = dict(params)
    lo = p["href"] - p["h"] / 2

    def entry(_t, s, *_):
        return s[0] - lo

    entry.terminal = True
    pre = solve_ivp(particle_rhs, (t[0], t[-1]), [p["y0"], p["v0"]], args=({**p, "t_entry": None},),
                    events=entry, rtol=1e-10, atol=1e-12, dense_output=True)
    t_entry = float(pre.t_events[0][0]) if len(pre.t_events[0]) else None
    p["t_entry"] = t_entry
    sol = solve_ivp(particle_rhs, (t[0], t[-1]), [p["y0"], p["v0"]], args=(p,), t_eval=t,
                    rtol=1e-10, atol=1e-12, max_step=float(t[1] - t[0]))
    return sol.y[0], sol.y[1], t_entry


@register_generator("particle_interface_synthetic")
def particle_interface_synthetic(*, seed: int, noise: float = 0.0,
                                 classes: tuple[str, ...] = ("minimum", "bouncing", "no_minimum"),
                                 per_class: int = 1, n_points: int = 801, t_max: float = 8.0,
                                 censor_last: bool = False,
                                 dataset_id: str = "particle_interface_synthetic") -> GeneratedData:
    """Public synthetic fixture for the particle–interface closure workflow.

    Synthetic stand-in for the restricted measured trajectories: positions
    sampled from the model above with expected event classes. ``noise`` adds
    Gaussian position noise with std ``noise * 1e-3`` (metres-scale record).
    ``censor_last`` truncates the final trajectory before recovery.
    """
    rng = np.random.default_rng(seed)
    base = {"rho1": 1000.0, "rho2": 1060.0, "href": 0.30, "h": 0.04, "g": 9.81, "rho_p": 1100.0,
            "k1": 8.0, "k2": 9.0, "y0": 0.0, "v0": 0.11}
    t = np.linspace(0.0, t_max, n_points)
    cols = {k: [] for k in ("t", "y")}
    gids, sids, meta = [], [], []
    j = 0
    for cls in classes:
        for _ in range(per_class):
            p = {**base, **PARTICLE_CLASS_PARAMS[cls]}
            y, v, t_entry = simulate_particle(p, t)
            tt = t
            if censor_last and cls == classes[-1] and _ == per_class - 1:
                cut = int(np.searchsorted(t, (t_entry or 0) + 0.6))
                tt, y = t[:cut], y[:cut]
            yy = y + (rng.normal(0, noise * 1e-3, y.size) if noise > 0 else 0.0)
            gid = f"traj{j:03d}"
            cols["t"].append(tt)
            cols["y"].append(yy)
            gids += [gid] * len(tt)
            sids += [f"{gid}_{i:05d}" for i in range(len(tt))]
            meta.append({"trajectory_id": gid, "expected_class": cls, "t_entry": t_entry,
                         "censored": len(tt) < len(t), **PARTICLE_CLASS_PARAMS[cls]})
            j += 1
    yprobe = np.linspace(0.0, 0.6, 121)
    from srdiscovery.dynamics.events import density_profile

    rho_probe = density_profile(yprobe, base["rho1"], base["rho2"], base["href"], base["h"])
    obs = ObservationSet(
        variables=[VariableSpec("t", "time", units="s"), VariableSpec("y", "state", units="m")],
        columns={k: np.concatenate(v) for k, v in cols.items()}, sample_ids=np.array(sids),
        group_ids=np.array(gids), layout="trajectory", time="t", dataset_id=dataset_id,
        version=f"seed{seed}-noise{noise:g}")
    return GeneratedData(obs, {}, "synthetic particle-interface model (public fixture; not the "
                                  "restricted measurements)",
                         {"trajectories": meta, "base_parameters": base,
                          "density_probe": {"y": yprobe.tolist(), "rho": rho_probe.tolist()},
                          "closure": "F_S = -A exp(-tau/T) cos(w tau), tau = max(0, t - t0)"})


# ---------------------------------------------------------------------------
# Graph-paper systems (Table 2 of the table-to-graph paper), discrete maps and
# delay equations. Parameter values are illustrative reconstructions.
# ---------------------------------------------------------------------------




CLOSURE_LAW = {"a": 24.0, "T": 0.4, "w": 2.0}


@register_generator("particle_interface_family")
def particle_interface_family(*, seed: int, noise: float = 0.0,
                              rho2_levels: tuple[float, ...] = (1010.0, 1030.0, 1060.0, 1080.0),
                              per_level: int = 3, n_points: int = 801, t_max: float = 8.0,
                              dataset_id: str = "particle_interface_family") -> GeneratedData:
    """One closure law, many conditions: ``F_S = -a * drho * H(tau) exp(-tau/T) cos(w tau)``
    with ``drho = (rho2 - rho1) / rho_p``. Different lower-layer densities produce
    no-minimum, minimum and bouncing trajectories under the *same* law (public
    synthetic stand-in for the restricted measurements)."""
    from srdiscovery.dynamics.events import process_trajectory

    rng = np.random.default_rng(seed)
    base = {"rho1": 1000.0, "href": 0.30, "h": 0.04, "g": 9.81, "rho_p": 1100.0, "k1": 8.0,
            "k2": 9.0, "y0": 0.0}
    t = np.linspace(0.0, t_max, n_points)
    runs, meta = [], []
    for rho2 in rho2_levels:
        for _ in range(per_level):
            drho = (rho2 - base["rho1"]) / base["rho_p"]
            p = {**base, "rho2": rho2, "v0": float(rng.uniform(0.10, 0.12)),
                 "A": CLOSURE_LAW["a"] * drho, "T": CLOSURE_LAW["T"], "w": CLOSURE_LAW["w"]}
            y, v, t_entry = simulate_particle(p, t)
            cls = process_trajectory(t, y, href=base["href"], h=base["h"]).event_class
            runs.append({"y": y, "drho": drho, "rho2": rho2})
            meta.append({"rho2": rho2, "drho": drho, "v0": p["v0"], "t_entry": t_entry,
                         "expected_class": cls})
    obs = _trajectory_obs(dataset_id, t, runs, states=["y"], statics=["drho", "rho2"],
                          units={"t": "s", "y": "m", "drho": "1", "rho2": "kg/m^3"}, seed=seed,
                          noise=0.0, rng=rng)
    if noise > 0:
        obs.columns["y"] = obs.columns["y"] + rng.normal(0, noise * 1e-3, len(obs))
    law = parse(f"-({CLOSURE_LAW['a']!r} * drho) * (pexp(-(tau / {CLOSURE_LAW['T']!r})) "
                f"* cos({CLOSURE_LAW['w']!r} * tau))")
    return GeneratedData(obs, {"closure": law}, "synthetic closure law (public fixture)",
                         {"base_parameters": base, "law": CLOSURE_LAW, "trajectories": meta,
                          "activation": "H(tau), tau = max(0, t - t0)"})


