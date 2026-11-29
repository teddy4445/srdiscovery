"""SciMED experiments A-E, ported from the original repository\n(LironSimon/SciMED@master; file hashes in benchmarks/papers/scimed/original_code.md)."""

from __future__ import annotations

import numpy as np

from srdiscovery.data.schema import ObservationSet, VariableSpec
from srdiscovery.expressions.parse import parse
from srdiscovery.systems.generators import (
    GeneratedData,
    register_generator,
)

# --------------------------------------------------------------------------------------
# SciMED experiments A-E, ported from the original repository
# (github.com/LironSimon/SciMED, branch master, fetched 2026-11-29; file hashes in
# papers/scimed/original_code.md). The original draws with the global NumPy RNG, so
# values are distributed identically but are not bit-identical.

SCIMED_REF = "LironSimon/SciMED@master (fetched 2026-11-29)"


def _rel_noise_global(rng, noise_max):
    """Original SFF case 2: ONE multiplicative factor (1 + s*U(0, noise_max)) for the
    whole dataset, s = +-1 (data_generators/steady_free_fall_with_drag_data_generator.py)."""
    return 1.0 + rng.uniform(0.0, noise_max) * rng.choice((-1.0, 1.0))


@register_generator("scimed_constant_acceleration")
def scimed_constant_acceleration(*, seed: int, noise: float = 0.02, n_samples: int = 400,
                                 a_range=(5.0, 9.0), t_range=(0.0, 10.0), v0_range=(0.0, 20.0),
                                 rounding: int | None = 2,
                                 dataset_id: str = "scimed_exp_a") -> GeneratedData:
    """SciMED experiment A: ``v = v0 + a t``. Original
    ``ConstantAccelerationDataGenerator.generate``: inputs rounded to 2 decimals, per-sample
    multiplicative target noise ``(1 + s U(0, noise))``, ``s = +-1``, result rounded."""
    rng = np.random.default_rng(seed)
    r = (lambda x: np.round(x, rounding)) if rounding is not None else (lambda x: x)
    a = r(rng.uniform(*a_range, n_samples))
    v0 = r(rng.uniform(*v0_range, n_samples))
    t = r(rng.uniform(*t_range, n_samples))
    eps = r(rng.uniform(0.0, noise, n_samples)) * rng.choice((-1.0, 1.0), n_samples)
    v = r((v0 + a * t) * (1 + eps))
    cols = {"v0": v0, "a": a, "t": t, "v": v}
    units = {"v0": "m/s", "a": "m/s^2", "t": "s", "v": "m/s"}
    obs = ObservationSet([VariableSpec(k, "target" if k == "v" else "input", units=units[k])
                          for k in cols], cols, np.array([f"s{i:04d}" for i in range(n_samples)]),
                         dataset_id=dataset_id, version=f"seed{seed}-noise{noise:g}")
    return GeneratedData(obs, {"v": parse("v0 + a * t")}, f"SciMED exp. A ({SCIMED_REF})",
                         {"paper_experiment": "A", "noise_model": "per-sample relative uniform",
                          "original": SCIMED_REF})


SFF_N_SUFFIX = ("11", "12", "13", "21", "23", "31", "32")


def _sff_baseline(rng, n, rhoa_range=(998.0, 1300.0), rhop_range=(0.0, 5000.0),
                  nu_range=(1e-6, 1.4e-6), re_range=(1.0, 100.0)):
    """Original ``SFFWDdataGenerator.generate_noiseless``."""
    rhoa = rng.uniform(*rhoa_range, n)
    nu = rng.uniform(*nu_range, n)
    re = rng.uniform(*re_range, n)
    rhop = rhoa + rng.uniform(*rhop_range, n)
    cd = 0.4 + 24.0 / re + 6.0 / (1 + re ** 0.5)
    d = np.power(cd * re * re * nu * nu * rhoa / (13.08 * (rhop - rhoa)), 1 / 3)
    v = re * nu / d
    return {"rhoa": rhoa, "V": v, "d": d, "rhop": rhop, "nu": nu, "Cd": cd, "Re": re}


@register_generator("scimed_settling")
def scimed_settling(*, seed: int, noise: float = 0.02, case: str = "C", n_samples: int = 10000,
                    dataset_id: str = "scimed_settling") -> GeneratedData:
    """SciMED experiments B-D (steady free fall with drag), original generator.

    ``Cd = 0.4 + 24/Re + 6/(1+sqrt(Re))``; ``d`` is solved from the force balance, so
    ``Cd = 13.08 (rhop - rhoa) d / (rhoa V^2)`` holds exactly (13.08 = 4g/3).

    * ``case="C"`` (original case 2): inputs rhoa, V, d, rhop; one dataset-level relative
      target noise factor.
    * ``case="C_guess"``: case C plus ``V2 = V^2`` and ``drho = rhop - rhoa``.
    * ``case="D"`` (original case 1): V and nu dropped after the target is computed; no
      noise (as in the original code).
    * ``case="B"`` (original case 3): 33 dimensionless features in 9 groups (Fr, AccFr,
      Num1, Num2 for seven N definitions, then Re, drho/rhoa, g d/V^2, nu g/V^3,
      rhop/rhoa); noiseless; target ``Cd = (4/3) * drho_rhoa * gd_V2``.
    """
    rng = np.random.default_rng(seed)
    b = _sff_baseline(rng, n_samples)
    g = 9.81
    ids = np.array([f"s{i:05d}" for i in range(n_samples)])
    units = {"rhoa": "kg/m^3", "rhop": "kg/m^3", "V": "m/s", "d": "m", "nu": "m^2/s", "Cd": "1",
             "V2": "m^2/s^2", "drho": "kg/m^3"}
    meta = {"paper_experiment": case, "original": SCIMED_REF}
    if case in ("C", "C_guess", "D"):
        cd = b["Cd"]
        if case != "D" and noise > 0:
            f = _rel_noise_global(rng, noise)
            cd = cd * f
            meta.update(noise_model="dataset-level relative factor", noise_factor=float(f))
        cols = {"rhoa": b["rhoa"], "V": b["V"], "d": b["d"], "rhop": b["rhop"]}
        if case == "C_guess":
            cols = {"V2": b["V"] ** 2, "drho": b["rhop"] - b["rhoa"], **cols}
        if case == "D":
            cols.pop("V")
        cols["Cd"] = cd
        ref = "13.08 * (rhop - rhoa) * d / (rhoa * V * V)" if case != "D" else None
        obs = ObservationSet([VariableSpec(k, "target" if k == "Cd" else "input",
                                           units=units[k]) for k in cols], cols, ids,
                             dataset_id=dataset_id, version=f"{case}-seed{seed}-noise{noise:g}")
        return GeneratedData(obs, {"Cd": parse(ref)} if ref else {},
                             f"SciMED exp. {case} ({SCIMED_REF})", meta)
    if case != "B":
        raise ValueError("case must be 'B', 'C', 'C_guess' or 'D'")
    rhoa, rhop, d, V, nu = b["rhoa"], b["rhop"], b["d"], b["V"], b["nu"]
    up = {"1": rhop - rhoa, "2": rhop, "3": rhoa}
    down = {"1": 0.5 * (rhop + rhoa), "2": rhop, "3": rhoa}
    N = {s: np.sqrt(g * up[s[0]] / (d * down[s[1]])) for s in SFF_N_SUFFIX}
    cols, groups = {}, []
    for prefix, fn in (("Num1", lambda s: g * d / (nu * N[s])),      # '1Num'
                       ("Num2", lambda s: V * V / (nu * N[s])),      # '2Num'
                       ("AccFr", lambda s: g / (V * N[s])),
                       ("Fr", lambda s: V / (d * N[s]))):
        names = [f"{prefix}_{s}" for s in SFF_N_SUFFIX]
        for s, nm in zip(SFF_N_SUFFIX, names):
            cols[nm] = fn(s)
        groups.append(names)
    for nm, val in (("Re", d * V / nu), ("drho_rhoa", (rhop - rhoa) / rhoa),
                    ("gd_V2", g * d / V ** 2), ("nug_V3", g * nu / V ** 3),
                    ("rhop_rhoa", rhop / rhoa)):
        cols[nm] = val
        groups.append([nm])
    cols["Cd"] = b["Cd"]
    obs = ObservationSet([VariableSpec(k, "target" if k == "Cd" else "input", units="1")
                          for k in cols], cols, ids, dataset_id=dataset_id,
                         version=f"B-seed{seed}")
    return GeneratedData(obs, {"Cd": parse("1.3333333333333333 * drho_rhoa * gd_V2")},
                         f"SciMED exp. B ({SCIMED_REF})",
                         {**meta, "feature_groups": groups,
                          "paper_names": {f"y{i + 1}": k for i, k in enumerate(list(cols)[:-1])}})


@register_generator("scimed_exp_e")
def scimed_exp_e(*, seed: int, noise: float = 0.02, n_samples: int = 10000,
                 feature_range=(1.0, 3.0), dataset_id: str = "scimed_exp_e") -> GeneratedData:
    """SciMED experiment E: ``f5 = 0.125 h1 h2 h3^2 h4^2`` from 12 similar-range features.

    **Reconstructed**: the original repository has no generator for this experiment
    (``paper_exp_runner.py`` routes it to case 3). Features h1..h12 are i.i.d.
    ``U(feature_range)``; target noise is per-sample relative uniform (2%, Table 4).
    Two feature groups ``[h5, h6]`` and ``[h11, h12]`` reduce 12 features to 10, as in
    the experiment-F description; h7 and h8 are the paper's wrong weight hypotheses.
    """
    rng = np.random.default_rng(seed)
    H = {f"h{i}": rng.uniform(*feature_range, n_samples) for i in range(1, 13)}
    f = 0.125 * H["h1"] * H["h2"] * H["h3"] ** 2 * H["h4"] ** 2
    f = f * (1 + rng.uniform(0, noise, n_samples) * rng.choice((-1.0, 1.0), n_samples))
    cols = {**H, "f": f}
    obs = ObservationSet([VariableSpec(k, "target" if k == "f" else "input") for k in cols],
                         cols, np.array([f"s{i:05d}" for i in range(n_samples)]),
                         dataset_id=dataset_id, version=f"seed{seed}-noise{noise:g}")
    groups = [["h1"], ["h2"], ["h3"], ["h4"], ["h5", "h6"], ["h7"], ["h8"], ["h9"], ["h10"],
              ["h11", "h12"]]
    return GeneratedData(obs, {"f": parse("0.125 * h1 * h2 * square(h3) * square(h4)")},
                         "SciMED exp. E (reconstructed from Table 3)",
                         {"paper_experiment": "E", "feature_groups": groups,
                          "reconstructed": True})


# --------------------------------------------------------------------------------------
# LLM-guided SR physics systems, ported from bilgesi/SR-LLM-Integration (main, fetched
# 2026-11-29; Apache-2.0; src/run_main_claim.py::generate_synthetic_data).

