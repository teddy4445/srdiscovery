"""RIED paper systems with the parameter ranges of the paper's Table 2 and appendix.

* ``ried_ball_drop`` - ``a = g - Cd rho pi r^2 v^2 / (2 m)`` (downward-positive), sampled
  from the exact quadratic-drag solution from release (``v0 = 0``) to first ground impact;
* ``ried_damped_pendulum`` - ``alpha = -(g/L) sin(theta) - (c/m) omega``,
  ``theta0 ~ U(pi/6, pi/2)``, ``omega0 = 0``;
* ``ried_collision`` - restitution law ``e = (v2 - v1) / (u1 - u2)`` with momentum
  conservation;
* ``ried_lorenz`` - Lorenz (10, 28, 8/3) derivative of one component (appendix);
* ``ried_logistic_map`` - ``x_{t+1} = r x_t (1 - x_t)`` in the stable, periodic or chaotic
  regime with per-group ``r`` (appendix).

Simulation length: the paper integrates the pendulum until ``|omega|, |theta| < 1e-6``;
here each trajectory is observed on ``n_points`` equally spaced times up to ``t_max``
(lightly damped pendulums would otherwise run for thousands of seconds). The ball drop
uses the closed-form solution instead of a 0.01 s integrator (identical law, no
integration error).
"""

from __future__ import annotations

import numpy as np

from srdiscovery.data.schema import ObservationSet, VariableSpec
from srdiscovery.expressions.parse import parse
from srdiscovery.systems.generators import GeneratedData, register_generator

G = 9.81
RHO = 1.225
RIED_REF = "RIED manuscript Table 2 / appendix (parameter ranges); generator reconstructed"


def _noisy(cols: dict, names, noise, rng):
    for k in names:
        cols[k] = cols[k] + rng.normal(0, noise * np.std(cols[k]), cols[k].size)


def _traj_obs(name, cols, gids, sids, roles, units, seed, noise):
    return ObservationSet(
        variables=[VariableSpec(k, roles.get(k, "input"), units=units.get(k, "unknown"))
                   for k in cols], columns=cols, sample_ids=np.array(sids),
        group_ids=np.array(gids), layout="trajectory", time="t", dataset_id=name,
        version=f"seed{seed}-noise{noise:g}")


@register_generator("ried_ball_drop")
def ried_ball_drop(*, seed: int, noise: float = 0.0, n_trajectories: int = 80,
                   n_points: int = 64, dataset_id: str = "ried_ball_drop") -> GeneratedData:
    """Ball drop under quadratic drag; maskable ``{Cd, m, r, v}``; target ``a``."""
    rng = np.random.default_rng(seed)
    rows = {k: [] for k in ("t", "h", "v", "Cd", "m", "r", "a")}
    gids, sids = [], []
    for i in range(n_trajectories):
        m, r, cd, h0 = (rng.uniform(100, 1000), rng.uniform(0.01, 2), rng.uniform(0.1, 1.5),
                        rng.uniform(100, 1000))
        k = cd * RHO * np.pi * r ** 2 / (2 * m)
        vt = np.sqrt(G / k)
        x = h0 * G / vt ** 2  # ln cosh(g T / vt) = x at impact
        T = vt / G * (x + np.log(2) if x > 30 else np.arccosh(np.exp(x)))
        t = np.linspace(0, T, n_points, endpoint=False)
        s = G * t / vt
        v = vt * np.tanh(s)
        lncosh = np.where(s > 30, s - np.log(2), np.log(np.cosh(np.minimum(s, 30))))
        rows["t"].append(t)
        rows["h"].append(h0 - vt ** 2 / G * lncosh)
        rows["v"].append(v)
        for key, val in (("Cd", cd), ("m", m), ("r", r)):
            rows[key].append(np.full(n_points, val))
        rows["a"].append(G - k * v ** 2)
        gids += [f"b{i:04d}"] * n_points
        sids += [f"b{i:04d}_{j:03d}" for j in range(n_points)]
    cols = {k: np.concatenate(v) for k, v in rows.items()}
    if noise > 0:
        _noisy(cols, ("h", "v", "a"), noise, rng)
    c = RHO * np.pi / 2
    units = {"t": "s", "h": "m", "v": "m/s", "Cd": "1", "m": "kg", "r": "m", "a": "m/s^2"}
    obs = _traj_obs(dataset_id, cols, gids, sids, {"t": "time", "a": "target"}, units, seed,
                    noise)
    return GeneratedData(obs, {"a": parse(f"9.81 - {c!r} * Cd * r * r * v * v / m")},
                         f"analytic ball drop with quadratic drag ({RIED_REF})",
                         {"maskable": ["Cd", "m", "r", "v"], "static": ["Cd", "m", "r"],
                          "dynamic": ["v"], "units": units})


@register_generator("ried_damped_pendulum")
def ried_damped_pendulum(*, seed: int, noise: float = 0.0, n_trajectories: int = 80,
                         n_points: int = 64, t_max: float = 20.0,
                         dataset_id: str = "ried_damped_pendulum") -> GeneratedData:
    """Damped pendulum; maskable ``{m, L, c, theta, omega}``; target ``alpha``."""
    from scipy.integrate import solve_ivp

    rng = np.random.default_rng(seed)
    t = np.linspace(0, t_max, n_points)
    rows = {k: [] for k in ("t", "theta", "omega", "m", "L", "c", "alpha")}
    gids, sids = [], []
    for i in range(n_trajectories):
        m, L, c, th0 = (rng.uniform(0.1, 10), rng.uniform(0.5, 5), rng.uniform(0.01, 1.0),
                        rng.uniform(np.pi / 6, np.pi / 2))
        sol = solve_ivp(lambda _t, y, L=L, c=c, m=m: [y[1], -(G / L) * np.sin(y[0])
                                                          - (c / m) * y[1]],
                        (0, t_max), [th0, 0.0], t_eval=t, rtol=1e-10, atol=1e-12,
                        method="DOP853")
        th, om = sol.y
        rows["t"].append(t)
        rows["theta"].append(th)
        rows["omega"].append(om)
        for key, val in (("m", m), ("L", L), ("c", c)):
            rows[key].append(np.full(n_points, val))
        rows["alpha"].append(-(G / L) * np.sin(th) - (c / m) * om)
        gids += [f"p{i:04d}"] * n_points
        sids += [f"p{i:04d}_{j:03d}" for j in range(n_points)]
    cols = {k: np.concatenate(v) for k, v in rows.items()}
    if noise > 0:
        _noisy(cols, ("theta", "omega", "alpha"), noise, rng)
    units = {"t": "s", "theta": "rad", "omega": "rad/s", "m": "kg", "L": "m", "c": "kg/s",
             "alpha": "rad/s^2"}
    obs = _traj_obs(dataset_id, cols, gids, sids, {"t": "time", "alpha": "target"}, units,
                    seed, noise)
    return GeneratedData(obs, {"alpha": parse("-((9.81 / L) * sin(theta)) - (c / m) * omega")},
                         f"analytic damped pendulum ({RIED_REF})",
                         {"maskable": ["m", "L", "c", "theta", "omega"],
                          "static": ["m", "L", "c"], "dynamic": ["theta", "omega"],
                          "units": units})


@register_generator("ried_collision")
def ried_collision(*, seed: int, noise: float = 0.0, n_events: int = 1280,
                   dataset_id: str = "ried_collision") -> GeneratedData:
    """1-D collision with restitution; maskable ``{m1, m2, u1, u2, v1, v2}``; target ``e``."""
    rng = np.random.default_rng(seed)
    m1, m2 = rng.uniform(0.01, 10, n_events), rng.uniform(0.01, 10, n_events)
    u1, u2 = rng.uniform(0.5, 10, n_events), rng.uniform(-10, -0.5, n_events)
    e = rng.uniform(0.1, 1.0, n_events)
    p = m1 * u1 + m2 * u2
    v1 = (p - m2 * e * (u1 - u2)) / (m1 + m2)
    v2 = (p + m1 * e * (u1 - u2)) / (m1 + m2)
    cols = {"m1": m1, "m2": m2, "u1": u1, "u2": u2, "v1": v1, "v2": v2, "e": e}
    if noise > 0:
        _noisy(cols, ("u1", "u2", "v1", "v2", "e"), noise, rng)
    units = {"m1": "kg", "m2": "kg", "u1": "m/s", "u2": "m/s", "v1": "m/s", "v2": "m/s",
             "e": "1"}
    ids = np.array([f"e{i:05d}" for i in range(n_events)])
    obs = ObservationSet([VariableSpec(k, "target" if k == "e" else "input", units=units[k])
                          for k in cols], cols, ids, group_ids=ids, dataset_id=dataset_id,
                         version=f"seed{seed}-noise{noise:g}")
    return GeneratedData(obs, {"e": parse("(v2 - v1) / (u1 - u2)")},
                         f"analytic restitution law ({RIED_REF})",
                         {"maskable": ["m1", "m2", "u1", "u2", "v1", "v2"],
                          "static": ["m1", "m2"], "dynamic": ["u1", "u2", "v1", "v2"],
                          "units": units})


LORENZ = {"x": "10 * (y - x)", "y": "x * (28 - z) - y", "z": "x * y - 2.6666666666666665 * z"}


@register_generator("ried_lorenz")
def ried_lorenz(*, seed: int, noise: float = 0.0, n_trajectories: int = 96,
                n_points: int = 128, dt_obs: float = 0.02, dt: float = 0.01,
                component: str = "x", dataset_id: str | None = None) -> GeneratedData:
    """Lorenz trajectories (RK4, step ``dt``; observed every ``dt_obs``); target is the
    analytic derivative ``d<component>`` of one state."""
    if component not in LORENZ:
        raise ValueError("component must be x, y or z")
    rng = np.random.default_rng(seed)

    def f(s):
        x, y, z = s
        return np.array([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z])

    stride = int(round(dt_obs / dt))
    rows = {k: [] for k in ("t", "x", "y", "z")}
    gids, sids = [], []
    for i in range(n_trajectories):
        s = np.array([rng.uniform(-15, 15), rng.uniform(-20, 20), rng.uniform(5, 35)])
        out = [s]
        for _ in range((n_points - 1) * stride):
            k1 = f(s)
            k2 = f(s + dt / 2 * k1)
            k3 = f(s + dt / 2 * k2)
            k4 = f(s + dt * k3)
            s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            out.append(s)
        S = np.array(out)[::stride]
        rows["t"].append(dt_obs * np.arange(n_points))
        for j, k in enumerate("xyz"):
            rows[k].append(S[:, j])
        gids += [f"l{i:03d}"] * n_points
        sids += [f"l{i:03d}_{j:03d}" for j in range(n_points)]
    cols = {k: np.concatenate(v) for k, v in rows.items()}
    tgt = f"d{component}"
    cols[tgt] = f(np.array([cols["x"], cols["y"], cols["z"]]))["xyz".index(component)]
    if noise > 0:
        _noisy(cols, ("x", "y", "z", tgt), noise, rng)
    obs = _traj_obs(dataset_id or f"ried_lorenz_{component}", cols, gids, sids,
                    {"t": "time", tgt: "target"}, {"t": "1"}, seed, noise)
    return GeneratedData(obs, {tgt: parse(LORENZ[component])},
                         "analytic Lorenz system (RIED appendix)",
                         {"maskable": ["x", "y", "z"], "dynamic": ["x", "y", "z"]})


LOGISTIC_REGIMES = {"stable": (2.6, 2.9), "periodic": (3.1, 3.4), "chaotic": (3.9, 3.99)}


@register_generator("ried_logistic_map")
def ried_logistic_map(*, seed: int, noise: float = 0.0, regime: str = "stable",
                      n_groups: int = 96, n_transitions: int = 40, min_lyapunov: float = 0.05,
                      protocol: str = "pooled", dataset_id: str | None = None) -> GeneratedData:
    """``x_next = r x (1 - x)``; ``n_transitions`` per trajectory; chaotic-regime ``r``
    values need a finite-time Lyapunov exponent above ``min_lyapunov`` (periodic windows
    excluded). Maskable ``{r}``.

    ``protocol="support_query"`` (RIED appendix): each parameter group holds an
    independent support and a query trajectory sharing ``r`` but not the initial state;
    the support rows are listed in ``metadata["support_sample_ids"]`` (static latents are
    estimated from them only; search and evaluation use the query rows)."""
    if protocol not in ("pooled", "support_query"):
        raise ValueError("protocol must be 'pooled' or 'support_query'")
    lo, hi = LOGISTIC_REGIMES[regime]
    rng = np.random.default_rng(seed)
    rows = {k: [] for k in ("t", "x", "r", "x_next")}
    gids, sids, support = [], [], []
    roles = ("support", "query") if protocol == "support_query" else ("run",)
    g = 0
    while g < n_groups:
        r = rng.uniform(lo, hi)
        trajs = []
        for _ in roles:
            x = [rng.uniform(0.1, 0.9)]
            for _ in range(n_transitions + 200):
                x.append(r * x[-1] * (1 - x[-1]))
            trajs.append(np.array(x))
        if regime == "chaotic":
            lyap = np.mean(np.log(np.abs(r * (1 - 2 * trajs[0][:-1])) + 1e-300))
            if lyap <= min_lyapunov:
                continue
        for k, (role, x) in enumerate(zip(roles, trajs)):
            x = x[: n_transitions + 1]
            # query steps follow the support steps on the group's clock so ordered
            # reconstructors see two contiguous sequences
            rows["t"].append(np.arange(n_transitions, dtype=float) + k * n_transitions)
            rows["x"].append(x[:-1])
            rows["x_next"].append(x[1:])
            rows["r"].append(np.full(n_transitions, r))
            ids = [f"g{g:03d}_{role}_{j:02d}" for j in range(n_transitions)]
            sids += ids
            gids += [f"g{g:03d}"] * n_transitions
            if role == "support":
                support += ids
        g += 1
    cols = {k: np.concatenate(v) for k, v in rows.items()}
    if noise > 0:
        _noisy(cols, ("x", "x_next"), noise, rng)
    obs = ObservationSet(
        variables=[VariableSpec(k, {"t": "time", "x_next": "target"}.get(k, "input"),
                                units="1") for k in cols],
        columns=cols, sample_ids=np.array(sids), group_ids=np.array(gids), layout="trajectory",
        time="t", dataset_id=dataset_id or f"ried_logistic_{regime}",
        version=f"seed{seed}-noise{noise:g}-{protocol}")
    meta = {"maskable": ["r"], "static": ["r"], "regime": regime, "protocol": protocol,
            "forecast": {"state": "x", "next": "x_next", "abs_tol": 0.1,
                         "cap": n_transitions}}
    if protocol == "support_query":
        meta["support_sample_ids"] = support
    return GeneratedData(obs, {"x_next": parse("r * x * (1 - x)")},
                         "analytic logistic map (RIED appendix)", meta)
