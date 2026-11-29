"""Deterministic data generators referenced by benchmark problem definitions.

Each generator returns a ``GeneratedData`` holding the observations and
the ground-truth reference (kept apart so workflows can route the reference
only to evaluation). Generators live in the installed package so that the
CPU-only default install can build every smoke fixture without downloads;
problem YAML files in ``benchmarks/problems`` refer to them by ID.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..data.schema import ObservationSet, VariableSpec
from ..expressions.ast import Expr
from ..expressions.parse import parse


@dataclass
class GeneratedData:
    observations: ObservationSet
    reference: dict[str, Expr]  # target/state -> reference expression
    reference_source: str
    metadata: dict = field(default_factory=dict)


GENERATORS: dict[str, Callable[..., GeneratedData]] = {}


def register_generator(name: str):
    def deco(fn):
        GENERATORS[name] = fn
        return fn

    return deco


@register_generator("hooke_spring")
def hooke_spring(*, seed: int, noise: float = 0.0, n_samples: int = 200,
                 k_range=(10.0, 100.0), x_range=(-0.2, 0.2), mass_range=(0.1, 2.0),
                 dataset_id: str = "hooke_spring") -> GeneratedData:
    """Restoring force of linear springs, ``force = -k * x``.

    ``mass`` is a distractor input that does not enter the law. ``noise`` is
    Gaussian with standard deviation ``noise * std(clean force)``.
    """
    rng = np.random.default_rng(seed)
    k = np.round(rng.uniform(*k_range, n_samples), 3)
    x = np.round(rng.uniform(*x_range, n_samples), 5)
    mass = np.round(rng.uniform(*mass_range, n_samples), 3)
    clean = -k * x
    force = clean + rng.normal(0.0, noise * float(np.std(clean)), n_samples) if noise > 0 else clean
    obs = ObservationSet(
        variables=[
            VariableSpec("k", "input", "spring constant", "N/m", tuple(k_range)),
            VariableSpec("x", "input", "displacement", "m", tuple(x_range)),
            VariableSpec("mass", "input", "attached mass (distractor)", "kg", tuple(mass_range)),
            VariableSpec("force", "target", "restoring force", "N"),
        ],
        columns={"k": k, "x": x, "mass": mass, "force": force},
        sample_ids=np.array([f"s{i:04d}" for i in range(n_samples)]),
        dataset_id=dataset_id,
        version=f"seed{seed}-noise{noise:g}",
    )
    return GeneratedData(obs, {"force": parse("-(k * x)")},
                         "analytic: Hooke's law F = -k x (generator ground truth)",
                         {"noise": noise, "n_samples": n_samples})


@register_generator("simple_harmonic_oscillator")
def simple_harmonic_oscillator(*, seed: int, noise: float = 0.0, n_trajectories: int = 20,
                               n_points: int = 101, t_max: float = 6.0, omega: float = 2.0,
                               x0_range=(-1.0, 1.0), v0_range=(-1.0, 1.0),
                               dataset_id: str = "simple_harmonic_oscillator") -> GeneratedData:
    """Trajectories of ``x'' = -omega^2 x`` from independent initial conditions.

    States are sampled from the exact analytic solution (no integrator error);
    ``noise`` adds Gaussian noise with std ``noise * std(state)`` per state.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, t_max, n_points)
    rows_t, rows_x, rows_v, gids, sids = [], [], [], [], []
    for r in range(n_trajectories):
        x0 = rng.uniform(*x0_range)
        v0 = rng.uniform(*v0_range)
        x = x0 * np.cos(omega * t) + v0 / omega * np.sin(omega * t)
        v = -x0 * omega * np.sin(omega * t) + v0 * np.cos(omega * t)
        rows_t.append(t)
        rows_x.append(x)
        rows_v.append(v)
        gids += [f"traj{r:03d}"] * n_points
        sids += [f"traj{r:03d}_t{j:04d}" for j in range(n_points)]
    tt, xx, vv = (np.concatenate(a) for a in (rows_t, rows_x, rows_v))
    if noise > 0:
        xx = xx + rng.normal(0, noise * float(np.std(xx)), xx.size)
        vv = vv + rng.normal(0, noise * float(np.std(vv)), vv.size)
    obs = ObservationSet(
        variables=[
            VariableSpec("t", "time", "time", "s"),
            VariableSpec("x", "state", "position", "m"),
            VariableSpec("v", "state", "velocity", "m/s"),
        ],
        columns={"t": tt, "x": xx, "v": vv},
        sample_ids=np.array(sids),
        group_ids=np.array(gids),
        layout="trajectory",
        time="t",
        dataset_id=dataset_id,
        version=f"seed{seed}-noise{noise:g}",
    )
    w2 = float(omega) ** 2
    return GeneratedData(obs, {"x": parse("v"), "v": parse(f"-({w2!r} * x)")},
                         f"analytic: x'' = -omega^2 x with omega={omega:g} (generator ground truth)",
                         {"noise": noise, "omega": omega, "n_trajectories": n_trajectories})


def get_generator(name: str) -> Callable[..., GeneratedData]:
    """Registered generator by name; extension packages are loaded on a miss."""
    if name not in GENERATORS:
        from ..plugins import load_extensions

        load_extensions()
    try:
        return GENERATORS[name]
    except KeyError as exc:
        raise KeyError(f"unknown generator {name!r}; known: {sorted(GENERATORS)}") from exc


def generate(name: str, **kwargs) -> GeneratedData:
    return get_generator(name)(**kwargs)


@register_generator("settling_sphere")
def settling_sphere(*, seed: int, noise: float = 0.0, n_samples: int = 104,
                    regime: str = "stokes", drop: tuple[str, ...] = (),
                    dataset_id: str = "settling_sphere") -> GeneratedData:
    """Terminal velocity of a settling sphere (feature groups with
    physically equivalent alternatives). Ranges and distractors are illustrative.

    * ``regime="stokes"``: ``v = (rho_p - rho_f) * g * d^2 / (18 * mu)``
    * ``regime="drag"``: ``v = sqrt(4 g d (rho_p - rho_f) / (3 Cd rho_f))``, Cd = 0.47

    Feature groups (one physically equivalent alternative per group):
    ``[d, r]``, ``[rho_p]``, ``[rho_f]``, ``[mu, nu]``; ``g`` is a column with
    constant value 9.81; ``temperature`` and ``width`` are distractors.
    ``drop`` removes columns *after* the target is computed (missing-feature studies).
    Noise is Gaussian on the target with std ``noise * std(v)``.
    """
    rng = np.random.default_rng(seed)
    d = rng.uniform(3e-4, 1e-3, n_samples) if regime == "stokes" else rng.uniform(0.005, 0.05,
                                                                                      n_samples)
    rho_p = rng.uniform(2000.0, 8000.0, n_samples)
    rho_f = rng.uniform(900.0, 1300.0, n_samples)
    mu = rng.uniform(0.05, 0.2, n_samples)
    g = np.full(n_samples, 9.81)
    if regime == "stokes":
        v = (rho_p - rho_f) * g * d ** 2 / (18.0 * mu)
        ref = "((rho_p - rho_f) * g * square(d)) / (18 * mu)"
    elif regime == "drag":
        v = np.sqrt(4.0 * g * d * (rho_p - rho_f) / (3.0 * 0.47 * rho_f))
        ref = "sqrt((4 * g * d * (rho_p - rho_f)) / (1.41 * rho_f))"
    else:
        raise ValueError("regime must be 'stokes' or 'drag'")
    if noise > 0:
        v = v + rng.normal(0.0, noise * float(np.std(v)), n_samples)
    cols = {"d": d, "r": d / 2.0, "rho_p": rho_p, "rho_f": rho_f, "mu": mu, "nu": mu / rho_f,
            "g": g, "temperature": rng.uniform(280.0, 320.0, n_samples),
            "width": rng.uniform(0.05, 0.5, n_samples), "v": v}
    units = {"d": "m", "r": "m", "rho_p": "kg/m^3", "rho_f": "kg/m^3", "mu": "Pa*s",
             "nu": "m^2/s", "g": "m/s^2", "temperature": "K", "width": "m", "v": "m/s"}
    for c in drop:
        cols.pop(c)
    variables = [VariableSpec(k, "target" if k == "v" else "input", units=units[k]) for k in cols]
    obs = ObservationSet(variables=variables, columns=cols,
                         sample_ids=np.array([f"s{i:04d}" for i in range(n_samples)]),
                         dataset_id=dataset_id, version=f"{regime}-seed{seed}-noise{noise:g}")
    return GeneratedData(obs, {"v": parse(ref)},
                         f"analytic settling-sphere law ({regime})", {"regime": regime, "dropped": list(drop),
                                       "feature_groups": [["d", "r"], ["rho_p"], ["rho_f"],
                                                          ["mu", "nu"]],
                                       "units": units})


@register_generator("friedman1")
def friedman1(*, seed: int, noise: float = 0.0, n_samples: int = 400, n_distractors: int = 5,
              dataset_id: str = "friedman1") -> GeneratedData:
    """Friedman #1: ``10 sin(pi x1 x2) + 20 (x3 - 0.5)^2 + 10 x4 + 5 x5`` plus distractors.

    Public synthetic tabular fixture for distillation smoke tests (stands in
    for the restricted/on-request tabular datasets).
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, (n_samples, 5 + n_distractors))
    y = (10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3]
         + 5 * X[:, 4])
    if noise > 0:
        y = y + rng.normal(0.0, noise * float(np.std(y)), n_samples)
    names = [f"x{i + 1}" for i in range(X.shape[1])]
    cols = {n: X[:, i] for i, n in enumerate(names)} | {"y": y}
    obs = ObservationSet(
        variables=[VariableSpec(n, "input") for n in names] + [VariableSpec("y", "target")],
        columns=cols, sample_ids=np.array([f"s{i:05d}" for i in range(n_samples)]),
        dataset_id=dataset_id, version=f"seed{seed}-noise{noise:g}")
    ref = "10 * sin(3.141592653589793 * x1 * x2) + 20 * square(x3 - 0.5) + 10 * x4 + 5 * x5"
    return GeneratedData(obs, {"y": parse(ref)}, "analytic Friedman #1", {"noise": noise})


@register_generator("two_body_collision")
def two_body_collision(*, seed: int, noise: float = 0.0, n_events: int = 300,
                       mass_levels: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
                       dataset_id: str = "two_body_collision") -> GeneratedData:
    """1-D elastic collision events (partial-observability benchmark).

    ``v1 = ((m1 - m2) u1 + 2 m2 u2) / (m1 + m2)``. Masses take discrete levels
    so that a latent-state reconstructor can, in principle, recover them from
    observed velocities. Each event is its own group (independent events).
    """
    rng = np.random.default_rng(seed)
    m1 = rng.choice(mass_levels, n_events)
    m2 = rng.choice(mass_levels, n_events)
    u1 = rng.uniform(0.5, 3.0, n_events)
    u2 = rng.uniform(-3.0, -0.5, n_events)
    v1 = ((m1 - m2) * u1 + 2 * m2 * u2) / (m1 + m2)
    v2 = ((m2 - m1) * u2 + 2 * m1 * u1) / (m1 + m2)
    if noise > 0:
        v1 = v1 + rng.normal(0, noise * np.std(v1), n_events)
        v2 = v2 + rng.normal(0, noise * np.std(v2), n_events)
    cols = {"m1": m1, "m2": m2, "u1": u1, "u2": u2, "v2": v2, "v1": v1}
    units = {"m1": "kg", "m2": "kg", "u1": "m/s", "u2": "m/s", "v1": "m/s", "v2": "m/s"}
    ids = np.array([f"e{i:04d}" for i in range(n_events)])
    obs = ObservationSet(
        variables=[VariableSpec(k, "target" if k == "v1" else "input", units=units[k])
                   for k in cols], columns=cols, sample_ids=ids, group_ids=ids,
        dataset_id=dataset_id, version=f"seed{seed}-noise{noise:g}")
    return GeneratedData(obs, {"v1": parse("((m1 - m2) * u1 + 2 * m2 * u2) / (m1 + m2)")},
                         "analytic elastic collision",
                         {"static_hidden_candidates": ["m1", "m2"], "units": units})


@register_generator("damped_pendulum")
def damped_pendulum(*, seed: int, noise: float = 0.0, n_trajectories: int = 24,
                    n_points: int = 120, t_max: float = 12.0, g: float = 9.81,
                    length_levels: tuple[float, ...] = (0.5, 1.0, 2.0),
                    damping_levels: tuple[float, ...] = (0.1, 0.3),
                    dataset_id: str = "damped_pendulum") -> GeneratedData:
    """``alpha = -(g/L) sin(theta) - (c/m) omega`` (partial-observability benchmark).

    Per trajectory ``L`` and ``c/m`` are drawn from discrete levels (static
    hidden candidates); ``theta`` and ``omega`` are dynamic states and the
    target ``alpha`` is the exact angular acceleration.
    """
    from scipy.integrate import solve_ivp

    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, t_max, n_points)
    rows: dict[str, list] = {k: [] for k in ("t", "theta", "omega", "L", "c", "alpha")}
    gids, sids = [], []
    for r in range(n_trajectories):
        L = float(rng.choice(length_levels))
        c = float(rng.choice(damping_levels))
        y0 = [rng.uniform(-1.2, 1.2), rng.uniform(-1.0, 1.0)]
        sol = solve_ivp(lambda _t, y, L=L, c=c: [y[1], -(g / L) * np.sin(y[0]) - c * y[1]],
                        (0, t_max), y0, t_eval=t, rtol=1e-10, atol=1e-12)
        th, om = sol.y
        rows["t"].append(t)
        rows["theta"].append(th)
        rows["omega"].append(om)
        rows["L"].append(np.full(n_points, L))
        rows["c"].append(np.full(n_points, c))
        rows["alpha"].append(-(g / L) * np.sin(th) - c * om)
        gids += [f"p{r:03d}"] * n_points
        sids += [f"p{r:03d}_t{j:04d}" for j in range(n_points)]
    cols = {k: np.concatenate(v) for k, v in rows.items()}
    if noise > 0:
        for k in ("theta", "omega", "alpha"):
            cols[k] = cols[k] + rng.normal(0, noise * np.std(cols[k]), cols[k].size)
    units = {"t": "s", "theta": "rad", "omega": "1/s", "L": "m", "c": "1/s", "alpha": "1/s^2"}
    roles = {"t": "time", "alpha": "target"}
    obs = ObservationSet(
        variables=[VariableSpec(k, roles.get(k, "input"), units=units[k]) for k in cols],
        columns=cols, sample_ids=np.array(sids), group_ids=np.array(gids), layout="trajectory",
        time="t", dataset_id=dataset_id, version=f"seed{seed}-noise{noise:g}")
    return GeneratedData(obs, {"alpha": parse(f"-(({g!r} / L) * sin(theta)) - c * omega")},
                         "analytic damped pendulum",
                         {"static_hidden_candidates": ["L", "c"],
                          "dynamic_hidden_candidates": ["omega"], "units": units})


def _trajectory_obs(name: str, t: np.ndarray, runs: list[dict[str, np.ndarray]], *,
                    states: list[str], units: dict[str, str], seed: int, noise: float,
                    statics: list[str] = (), rng=None, roles: dict | None = None) -> ObservationSet:
    rng = rng or np.random.default_rng(seed)
    cols: dict[str, list] = {k: [] for k in ["t", *states, *statics]}
    gids, sids = [], []
    for r, run in enumerate(runs):
        n = len(run.get("t", t))
        cols["t"].append(run.get("t", t))
        for s in states:
            cols[s].append(run[s])
        for s in statics:
            cols[s].append(np.full(n, run[s]))
        gids += [f"r{r:03d}"] * n
        sids += [f"r{r:03d}_{j:05d}" for j in range(n)]
    out = {k: np.concatenate(v) for k, v in cols.items()}
    if noise > 0:
        for s in states:
            out[s] = out[s] + rng.normal(0, noise * np.std(out[s]), out[s].size)
    roles = {"t": "time", **{s: "state" for s in states}, **{s: "input" for s in statics},
             **(roles or {})}
    return ObservationSet(
        variables=[VariableSpec(k, roles[k], units=units.get(k, "unknown")) for k in out],
        columns=out, sample_ids=np.array(sids), group_ids=np.array(gids), layout="trajectory",
        time="t", dataset_id=name, version=f"seed{seed}-noise{noise:g}")


@register_generator("logistic_map")
def logistic_map(*, seed: int, noise: float = 0.0, n_trajectories: int = 12, n_steps: int = 40,
                 r: float = 3.7, dataset_id: str = "logistic_map") -> GeneratedData:
    """Discrete map ``x[k+1] = r x[k] (1 - x[k])`` from independent initial values."""
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(n_trajectories):
        x = [rng.uniform(0.1, 0.9)]
        for _ in range(n_steps):
            x.append(r * x[-1] * (1 - x[-1]))
        runs.append({"x": np.array(x)})
    t = np.arange(n_steps + 1, dtype=float)
    obs = _trajectory_obs(dataset_id, t, runs, states=["x"], units={"t": "1", "x": "1"},
                          seed=seed, noise=noise, rng=rng)
    return GeneratedData(obs, {"x": parse(f"{r!r} * x * (1 - x)")},
                         f"analytic logistic map r={r:g}", {"model_form": "discrete_map"})


@register_generator("delayed_logistic")
def delayed_logistic(*, seed: int, noise: float = 0.0, n_trajectories: int = 10,
                     n_points: int = 201, t_max: float = 20.0, r: float = 1.0, tau: float = 1.0,
                     dataset_id: str = "delayed_logistic") -> GeneratedData:
    """Hutchinson equation ``x' = r x(t) (1 - x(t - tau))`` with constant history."""
    from ..dynamics.discrete import DelaySimulator
    from ..expressions.models import EquationModel, EquationSystem

    rng = np.random.default_rng(seed)
    sys_ = EquationSystem(("x",), {"x": EquationModel(parse(f"{r!r} * x * (1 - x_lag)"), "x",
                                                      ("x", "x_lag"), model_form="delay")},
                          model_form="delay", exogenous=("x_lag",))
    t = np.linspace(0, t_max, n_points)
    runs = []
    for _ in range(n_trajectories):
        h = rng.uniform(0.1, 0.5)
        res = DelaySimulator(tau=tau, dt=0.005).rollout(sys_, [h], t)
        runs.append({"x": res.y[:, 0], "history": h})
    obs = _trajectory_obs(dataset_id, t, runs, states=["x"], units={"t": "s", "x": "1"},
                          seed=seed, noise=noise, rng=rng)
    return GeneratedData(obs, {"x": parse(f"{r!r} * x * (1 - x_lag)")},
                         f"analytic delayed logistic r={r:g}, tau={tau:g}",
                         {"model_form": "delay", "tau": tau,
                          "histories": [float(rr["history"]) for rr in runs]})


@register_generator("mackey_glass")
def mackey_glass(*, seed: int, noise: float = 0.0, n_trajectories: int = 6, n_points: int = 301,
                 t_max: float = 150.0, beta: float = 0.2, gamma: float = 0.1, n: float = 10.0,
                 tau: float = 17.0, dataset_id: str = "mackey_glass") -> GeneratedData:
    """``x' = beta x_tau / (1 + x_tau^n) - gamma x`` with constant history."""
    from ..dynamics.discrete import DelaySimulator
    from ..expressions.models import EquationModel, EquationSystem

    rng = np.random.default_rng(seed)
    nn = int(n)
    powx = "*".join(["x_lag"] * nn)
    expr = parse(f"{beta!r} * x_lag / (1 + {powx}) - {gamma!r} * x")
    sys_ = EquationSystem(("x",), {"x": EquationModel(expr, "x", ("x", "x_lag"), model_form="delay")},
                          model_form="delay", exogenous=("x_lag",))
    t = np.linspace(0, t_max, n_points)
    runs = []
    for _ in range(n_trajectories):
        h = rng.uniform(0.5, 1.2)
        runs.append({"x": DelaySimulator(tau=tau, dt=0.05).rollout(sys_, [h], t).y[:, 0],
                     "history": h})
    obs = _trajectory_obs(dataset_id, t, runs, states=["x"], units={"t": "s", "x": "1"},
                          seed=seed, noise=noise, rng=rng)
    return GeneratedData(obs, {"x": expr}, "analytic Mackey-Glass",
                         {"model_form": "delay", "tau": tau,
                          "histories": [float(rr["history"]) for rr in runs]})


@register_generator("duffing")
def duffing(*, seed: int, noise: float = 0.0, n_trajectories: int = 12, n_points: int = 151,
            t_max: float = 15.0, delta: float = 0.2, alpha: float = 1.0, beta: float = 0.5,
            dataset_id: str = "duffing") -> GeneratedData:
    """Unforced Duffing oscillator ``x'' = -delta v - alpha x - beta x^3``."""
    from scipy.integrate import solve_ivp

    rng = np.random.default_rng(seed)
    t = np.linspace(0, t_max, n_points)
    runs = []
    for _ in range(n_trajectories):
        y0 = [rng.uniform(-1.5, 1.5), rng.uniform(-1, 1)]
        sol = solve_ivp(lambda _t, y: [y[1], -delta * y[1] - alpha * y[0] - beta * y[0] ** 3],
                        (0, t_max), y0, t_eval=t, rtol=1e-10, atol=1e-12)
        runs.append({"x": sol.y[0], "v": sol.y[1]})
    obs = _trajectory_obs(dataset_id, t, runs, states=["x", "v"],
                          units={"t": "s", "x": "m", "v": "m/s"}, seed=seed, noise=noise, rng=rng)
    return GeneratedData(obs, {"x": parse("v"), "v": parse(
        f"-({delta!r} * v) - {alpha!r} * x - {beta!r} * cube(x)")}, "analytic Duffing", {})


@register_generator("capacitor_charging")
def capacitor_charging(*, seed: int, noise: float = 0.0, n_trajectories: int = 12,
                       n_points: int = 101, t_max: float = 5.0, dataset_id: str = "capacitor"
                       ) -> GeneratedData:
    """RC charging ``dV/dt = (Vs - V) / (R C)`` with per-run supply ``Vs`` and ``RC``."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, t_max, n_points)
    runs = []
    for _ in range(n_trajectories):
        vs, rc = rng.uniform(1, 10), rng.uniform(0.5, 2.0)
        runs.append({"V": vs * (1 - np.exp(-t / rc)), "Vs": vs, "RC": rc})
    obs = _trajectory_obs(dataset_id, t, runs, states=["V"], statics=["Vs", "RC"],
                          units={"t": "s", "V": "V", "Vs": "V", "RC": "s"}, seed=seed,
                          noise=noise, rng=rng)
    return GeneratedData(obs, {"V": parse("(Vs - V) / RC")}, "analytic RC charging", {})


@register_generator("stefan_boltzmann")
def stefan_boltzmann(*, seed: int, noise: float = 0.0, n_samples: int = 200,
                     dataset_id: str = "stefan_boltzmann") -> GeneratedData:
    """Radiated power ``P = eps sigma A T^4`` (sigma = 5.670374e-8)."""
    rng = np.random.default_rng(seed)
    eps, A, T = rng.uniform(0.1, 1, n_samples), rng.uniform(0.1, 2, n_samples), \
        rng.uniform(200, 800, n_samples)
    P = eps * 5.670374e-8 * A * T ** 4
    if noise > 0:
        P = P + rng.normal(0, noise * np.std(P), n_samples)
    cols = {"eps": eps, "A": A, "T": T, "P": P}
    units = {"eps": "1", "A": "m^2", "T": "K", "P": "W"}
    obs = ObservationSet([VariableSpec(k, "target" if k == "P" else "input", units=units[k])
                          for k in cols], cols, np.array([f"s{i:04d}" for i in range(n_samples)]),
                         dataset_id=dataset_id, version=f"seed{seed}-noise{noise:g}")
    return GeneratedData(obs, {"P": parse("5.670374e-08 * eps * A * square(square(T))")},
                         "analytic Stefan-Boltzmann", {})


@register_generator("beer_lambert")
def beer_lambert(*, seed: int, noise: float = 0.0, n_samples: int = 200,
                 dataset_id: str = "beer_lambert") -> GeneratedData:
    """Transmitted intensity ``I = I0 exp(-eps c l)``."""
    rng = np.random.default_rng(seed)
    i0, e, c, path = (rng.uniform(1, 10, n_samples), rng.uniform(0.1, 2, n_samples),
                      rng.uniform(0.1, 1, n_samples), rng.uniform(0.1, 2, n_samples))
    out = i0 * np.exp(-e * c * path)
    if noise > 0:
        out = out + rng.normal(0, noise * np.std(out), n_samples)
    cols = {"I0": i0, "eps": e, "c": c, "l": path, "I": out}
    units = {"I0": "W/m^2", "eps": "m^2/mol", "c": "mol/m^3", "l": "m", "I": "W/m^2"}
    obs = ObservationSet([VariableSpec(k, "target" if k == "I" else "input", units=units[k])
                          for k in cols], cols,
                         np.array([f"s{i:04d}" for i in range(n_samples)]), dataset_id=dataset_id,
                         version=f"seed{seed}-noise{noise:g}")
    return GeneratedData(obs, {"I": parse("I0 * exp(-(eps * c * l))")}, "analytic Beer-Lambert", {})


def _field_obs(name, t, xg, fields, *, seed, noise, rng):
    rows = {"t": [], "x": [], "u": []}
    gids, sids = [], []
    for r, U in enumerate(fields):
        T, X = np.meshgrid(t, xg, indexing="ij")
        rows["t"].append(T.ravel())
        rows["x"].append(X.ravel())
        rows["u"].append(U.ravel())
        gids += [f"r{r:03d}"] * U.size
        sids += [f"r{r:03d}_t{i:04d}_x{j:03d}" for i in range(len(t)) for j in range(len(xg))]
    cols = {k: np.concatenate(v) for k, v in rows.items()}
    if noise > 0:
        cols["u"] = cols["u"] + rng.normal(0, noise * np.std(cols["u"]), cols["u"].size)
    return ObservationSet([VariableSpec("t", "time", units="s"), VariableSpec("x", "coordinate",
                                                                            units="m"),
                           VariableSpec("u", "state")], cols, np.array(sids),
                          group_ids=np.array(gids), layout="trajectory", time="t",
                          dataset_id=name, version=f"seed{seed}-noise{noise:g}")


@register_generator("heat_1d")
def heat_1d(*, seed: int, noise: float = 0.0, n_runs: int = 6, nx: int = 32, nt: int = 41,
            t_max: float = 0.5, kappa: float = 0.1, dataset_id: str = "heat_1d") -> GeneratedData:
    """1-D heat equation ``u_t = kappa u_xx`` on [0, 1], zero-flux boundaries,
    random cosine-mode initial conditions (exact modal solution)."""
    rng = np.random.default_rng(seed)
    dx = 1.0 / nx
    xg = dx * (np.arange(nx) + 0.5)
    t = np.linspace(0, t_max, nt)
    fields = []
    for _ in range(n_runs):
        a = rng.normal(0, 1, 3)
        U = 1.0 + sum(a[m - 1] * np.exp(-kappa * (m * np.pi) ** 2 * t)[:, None]
                      * np.cos(m * np.pi * xg)[None, :] for m in (1, 2, 3))
        fields.append(U)
    obs = _field_obs(dataset_id, t, xg, fields, seed=seed, noise=noise, rng=rng)
    return GeneratedData(obs, {"u": parse(f"{kappa!r} * u_xx")}, "analytic heat equation",
                         {"model_form": "pde_rhs", "dx": dx, "bc": "neumann", "grid": xg.tolist(),
                          "times": t.tolist()})


@register_generator("burgers_1d")
def burgers_1d(*, seed: int, noise: float = 0.0, n_runs: int = 4, nx: int = 64, nt: int = 41,
               t_max: float = 0.5, nu: float = 0.05, dataset_id: str = "burgers_1d") -> GeneratedData:
    """Viscous Burgers ``u_t = -u u_x + nu u_xx`` (periodic), simulated with a
    fine method-of-lines solve (reference numerics, not exact)."""
    from ..dynamics.discrete import PDE1DSimulator
    from ..expressions.models import EquationModel, EquationSystem

    rng = np.random.default_rng(seed)
    dx = 1.0 / nx
    xg = dx * (np.arange(nx) + 0.5)
    t = np.linspace(0, t_max, nt)
    expr = parse(f"-(u * u_x) + {nu!r} * u_xx")
    sys_ = EquationSystem(("u",), {"u": EquationModel(expr, "u", ("u", "u_x", "u_xx", "x"),
                                                      model_form="pde_rhs")},
                          model_form="pde_rhs", exogenous=("u_x", "u_xx", "x"))
    sim = PDE1DSimulator(dx=dx, bc="periodic", grid=xg, rtol=1e-8, atol=1e-10)
    fields = []
    for _ in range(n_runs):
        a, ph = rng.uniform(0.5, 1.0), rng.uniform(0, 2 * np.pi)
        fields.append(sim.rollout(sys_, a * np.sin(2 * np.pi * xg + ph), t).y)
    obs = _field_obs(dataset_id, t, xg, fields, seed=seed, noise=noise, rng=rng)
    return GeneratedData(obs, {"u": expr}, "Burgers (method-of-lines reference)",
                         {"model_form": "pde_rhs", "dx": dx, "bc": "periodic", "grid": xg.tolist(),
                          "times": t.tolist()})


@register_generator("heat_2d")
def heat_2d(*, seed: int, noise: float = 0.0, n_runs: int = 16, n: int = 12, nt: int = 17,
            t_max: float = 0.5, kappa: float = 0.1, n_modes: int = 4,
            dataset_id: str = "heat_2d") -> GeneratedData:
    """2-D heat equation ``u_t = kappa * lap(u)`` on the unit square, zero-flux walls.

    Exact in continuous time for the five-point cell-centred Neumann Laplacian: the
    solution is a sum of its discrete eigenmodes ``cos(m pi (i + 1/2) / n)`` with
    eigenvalues ``-(4 / dx^2) sin^2(m pi / (2 n))``. Long format: one row per
    (run, t, x, y)."""
    rng = np.random.default_rng(seed)
    dx = 1.0 / n
    g = dx * (np.arange(n) + 0.5)
    t = np.linspace(0, t_max, nt)
    m = np.arange(n_modes)
    phi = np.cos(np.pi * np.outer(m, np.arange(n) + 0.5) / n)  # [mode, cell]
    lam = (4 / dx ** 2) * np.sin(m * np.pi / (2 * n)) ** 2
    rows = {"t": [], "x": [], "y": [], "u": []}
    gids, sids = [], []
    T, X, Y = np.meshgrid(t, g, g, indexing="ij")
    for r in range(n_runs):
        a = rng.normal(0, 1, (n_modes, n_modes)) / (1 + m[:, None] + m[None, :])
        a[0, 0] = 1.0
        decay = np.exp(-kappa * (lam[:, None] + lam[None, :])[None] * t[:, None, None])
        U = np.einsum("tpq,pq,pi,qj->tij", decay, a, phi, phi)
        for k, v in (("t", T), ("x", X), ("y", Y), ("u", U)):
            rows[k].append(v.ravel())
        gids += [f"r{r:03d}"] * U.size
        sids += [f"r{r:03d}_t{i:03d}_x{j:02d}_y{k:02d}" for i in range(nt) for j in range(n)
                 for k in range(n)]
    cols = {k: np.concatenate(v) for k, v in rows.items()}
    if noise > 0:
        cols["u"] = cols["u"] + rng.normal(0, noise * np.std(cols["u"]), cols["u"].size)
    obs = ObservationSet([VariableSpec("t", "time", units="s"),
                          VariableSpec("x", "coordinate", units="m"),
                          VariableSpec("y", "coordinate", units="m"), VariableSpec("u", "state")],
                         cols, np.array(sids), group_ids=np.array(gids), layout="trajectory",
                         time="t", dataset_id=dataset_id, version=f"seed{seed}-noise{noise:g}")
    return GeneratedData(obs, {"u_t": parse(f"{kappa!r} * lap_u")}, "analytic 2-D heat equation",
                         {"model_form": "pde_rhs", "dx": dx, "bc": "neumann", "n": n,
                          "times": t.tolist(), "kappa": kappa})


from . import tabular_files as _tabular_files  # noqa: E402,F401  (registers generators)
