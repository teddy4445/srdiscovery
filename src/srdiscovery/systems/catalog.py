"""Problem catalog: ``<root>/<family>/<name>.yaml`` definitions that tie a registered data
generator to a target, split policy and grammar.

Search roots, in order: explicit ``paths``, ``$SRDISCOVERY_PROBLEM_PATH``, the problems
shipped with the library (``srdiscovery/systems/problems``), roots registered by
extensions (``register_problem_path``), and a ``problems/`` directory found from the
working directory upwards.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .generators import GeneratedData, generate, get_generator

PROBLEM_KINDS = ("tabular", "trajectory")


NOISE_TYPES = ("target", "inputs", "both", "inputs_gaussian", "both_gaussian",
               "target_biased", "inputs_biased", "both_biased",
               "all_gaussian", "all_student_t", "all_impulsive", "all_drift")
#: Non-Gaussian families applied to every input, target
#: and state column ("all_*"): Student-t with ``STUDENT_T_DOF`` degrees of freedom scaled
#: to std ``level*std(x)``; impulsive mixture: N(0, level) w.p. 1-p, N(0, OUTLIER_SCALE*level)
#: w.p. ``IMPULSE_P``; drift: linear-in-time bias reaching ``level*std(x)`` at the end of
#: each run (or of the table) plus N(0, level/2) white noise.
STUDENT_T_DOF = 3.0
IMPULSE_P = 0.05
OUTLIER_SCALE = 10.0
#: Mean of biased noise as a fraction of each column's mean.
NOISE_BIAS = 0.01


def add_gaussian_noise(gen: GeneratedData, level: float, *, seed: int, columns: str,
                       bias: float = 0.0) -> GeneratedData:
    """``x + N(bias * mean(x), (level * std(x))^2)`` on the target, the inputs or both."""
    import numpy as np

    from .._seeding import derive_seed

    rng = np.random.default_rng(derive_seed(seed, "gaussian_noise", columns, bias))
    obs = gen.observations
    cols = dict(obs.columns)
    roles = {"target": ("target",), "inputs": ("input",), "both": ("input", "target")}[columns]
    noisy = [v.id for v in obs.variables if v.role in roles]
    for c in noisy:
        x = cols[c]
        cols[c] = x + rng.normal(bias * float(np.mean(x)), level * float(np.std(x)), len(x))
    from dataclasses import replace

    new = replace(obs, columns=cols, version=f"{obs.version}-{columns}gauss{level:g}-bias{bias:g}")
    return replace(gen, observations=new, metadata={**gen.metadata, "added_noise": {
        "level": level, "bias_fraction_of_mean": bias, "columns": noisy, "model": "gaussian"}})


def add_noise_family(gen: GeneratedData, level: float, *, seed: int, family: str
                     ) -> GeneratedData:
    """Noise of ``family`` (gaussian, student_t, impulsive, drift) on every input, target
    and state column; scale ``level * std(column)``."""
    from dataclasses import replace

    import numpy as np

    from .._seeding import derive_seed

    rng = np.random.default_rng(derive_seed(seed, "noise_family", family))
    obs = gen.observations
    cols = dict(obs.columns)
    noisy = [v.id for v in obs.variables if v.role in ("input", "target", "state")]
    if obs.group_ids is not None and obs.time:
        groups, t = obs.group_ids, obs.columns[obs.time]
    else:
        groups, t = np.zeros(len(obs), int), np.arange(len(obs), dtype=float)
    frac = np.zeros(len(obs))
    for g in np.unique(groups):
        m = groups == g
        span = np.ptp(t[m])
        frac[m] = (t[m] - t[m].min()) / span if span > 0 else 0.0
    for c in noisy:
        x = cols[c]
        s = level * float(np.std(x))
        n = len(x)
        if family == "gaussian":
            e = rng.normal(0, s, n)
        elif family == "student_t":
            nu = STUDENT_T_DOF
            e = rng.standard_t(nu, n) * s * np.sqrt((nu - 2) / nu)
        elif family == "impulsive":
            out = rng.random(n) < IMPULSE_P
            e = np.where(out, rng.normal(0, OUTLIER_SCALE * s, n), rng.normal(0, s, n))
        elif family == "drift":
            e = s * frac + rng.normal(0, s / 2, n)
        else:
            raise ValueError(f"unknown noise family {family!r}")
        cols[c] = x + e
    new = replace(obs, columns=cols, version=f"{obs.version}-{family}{level:g}")
    return replace(gen, observations=new, metadata={**gen.metadata, "added_noise": {
        "level": level, "columns": noisy, "model": family,
        **({"dof": STUDENT_T_DOF} if family == "student_t" else {}),
        **({"p": IMPULSE_P, "outlier_scale": OUTLIER_SCALE} if family == "impulsive" else {})}})


def add_input_noise(gen: GeneratedData, level: float, *, seed: int) -> GeneratedData:
    """Relative uniform noise on input columns, applied after the target was computed."""
    import numpy as np

    from .._seeding import derive_seed

    rng = np.random.default_rng(derive_seed(seed, "input_noise"))
    obs = gen.observations
    cols = dict(obs.columns)
    noisy = [v.id for v in obs.variables if v.role == "input"]
    for c in noisy:
        cols[c] = cols[c] * (1 + rng.uniform(-level, level, len(cols[c])))
    from dataclasses import replace

    new = replace(obs, columns=cols, version=f"{obs.version}-inputnoise{level:g}")
    return replace(gen, observations=new,
                   metadata={**gen.metadata, "input_noise": {"level": level, "columns": noisy,
                                                             "model": "relative_uniform"}})
ENV_VAR = "SRDISCOVERY_PROBLEM_PATH"


@dataclass(frozen=True)
class ProblemSpec:
    problem_id: str
    kind: str
    model_form: str
    generator: str
    parameters: dict[str, Any]
    target: str | None = None
    states: tuple[str, ...] = ()
    time: str | None = None
    split: dict[str, Any] = field(default_factory=dict)
    grammar: dict[str, Any] = field(default_factory=dict)
    solver: dict[str, Any] = field(default_factory=dict)
    derivatives: dict[str, Any] = field(default_factory=dict)
    structure_rtol: float = 0.02
    source_path: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def generate(self, *, seed: int, noise: float = 0.0, noise_type: str = "target",
                 **overrides) -> GeneratedData:
        """``noise_type``: ``target`` (the generator's own target-noise model), ``inputs``
        (relative uniform noise ``x (1 + U(-noise, noise))`` on every input column, clean
        target) or ``both`` (noise-placement studies)."""
        params = {**self.parameters, **overrides}
        if noise_type == "target":
            return generate(self.generator, seed=seed, noise=noise, **params)
        if noise_type not in NOISE_TYPES:
            raise ValueError(f"noise_type must be one of {NOISE_TYPES}")
        if noise_type in ("inputs", "both"):
            gen = generate(self.generator, seed=seed,
                           noise=noise if noise_type == "both" else 0.0, **params)
            return add_input_noise(gen, noise, seed=seed)
        if noise_type.startswith("all_"):
            gen = generate(self.generator, seed=seed, noise=0.0, **params)
            return add_noise_family(gen, noise, seed=seed, family=noise_type[4:])
        # Gaussian families (LLM-guided SR Tables 3-4): std = level * std(column);
        # "_biased" adds mean NOISE_BIAS * mean(column)
        biased = noise_type.endswith("_biased")
        where = noise_type.rsplit("_", 1)[0]
        gen = generate(self.generator, seed=seed, noise=0.0, **params)
        return add_gaussian_noise(gen, noise, seed=seed, columns=where,
                                  bias=NOISE_BIAS if biased else 0.0)

    @classmethod
    def from_dict(cls, d: dict, source_path: str | None = None) -> ProblemSpec:
        errors = validate_problem_dict(d)
        if errors:
            raise ValueError(f"invalid problem definition {source_path or ''}: " + "; ".join(errors))
        return cls(
            problem_id=d["problem_id"],
            kind=d["kind"],
            model_form=d.get("model_form", "explicit_map"),
            generator=d["generator"],
            parameters=dict(d.get("parameters", {})),
            target=d.get("target"),
            states=tuple(d.get("states", ())),
            time=d.get("time"),
            split=dict(d.get("split", {})),
            grammar=dict(d.get("grammar", {})),
            solver=dict(d.get("solver", {})),
            derivatives=dict(d.get("derivatives", {})),
            structure_rtol=float(d.get("structure_rtol", 0.02)),
            source_path=source_path,
            raw=dict(d),
        )


def validate_problem_dict(d: Any) -> list[str]:
    errs: list[str] = []
    if not isinstance(d, dict):
        return ["problem definition must be a mapping"]
    if d.get("schema_version") != 1:
        errs.append("schema_version must be 1")
    for k in ("problem_id", "kind", "generator"):
        if k not in d:
            errs.append(f"missing key {k!r}")
    if d.get("kind") not in PROBLEM_KINDS:
        errs.append(f"kind must be one of {PROBLEM_KINDS}")
    try:
        get_generator(d.get("generator"))
        known = True
    except KeyError:
        known = False
    if not known:
        errs.append(f"unknown generator {d.get('generator')!r}")
    if d.get("kind") == "tabular" and not d.get("target"):
        errs.append("tabular problems need a target")
    if d.get("kind") == "trajectory" and (not d.get("states") or not d.get("time")):
        errs.append("trajectory problems need states and time")
    return errs


BUILTIN_PROBLEMS = Path(__file__).resolve().parent / "problems"
_EXTRA_ROOTS: list[Path] = []


def register_problem_path(path: str | Path) -> None:
    """Add a catalog root (used by extension packages)."""
    p = Path(path).resolve()
    if p not in _EXTRA_ROOTS:
        _EXTRA_ROOTS.append(p)


def search_paths(extra: Sequence[str | Path] = (), start: Path | None = None) -> list[Path]:
    from ..plugins import load_extensions

    load_extensions()
    paths: list[Path] = [Path(p) for p in extra]
    env = os.environ.get(ENV_VAR)
    if env:
        paths += [Path(p) for p in env.split(os.pathsep) if p]
    paths.append(BUILTIN_PROBLEMS)
    paths += _EXTRA_ROOTS
    for base in [start, Path.cwd()]:
        if base is None:
            continue
        base = base.resolve()
        for anc in [base, *base.parents]:
            cand = anc / "problems"
            if cand.is_dir():
                paths.append(cand)
                break
    seen, out = set(), []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(rp)
    return out


def load_problem(problem_id: str, *, paths: Sequence[str | Path] = (),
                 start: Path | None = None) -> ProblemSpec:
    """Resolve ``family/name`` against the catalog search paths."""
    if ".." in Path(problem_id).parts:
        raise ValueError("problem IDs may not contain '..'")
    tried = []
    for root in search_paths(paths, start):
        f = root / f"{problem_id}.yaml"
        tried.append(str(f))
        if f.is_file():
            with open(f, encoding="utf-8") as fh:
                data = yaml.safe_load(fh)
            spec = ProblemSpec.from_dict(data, str(f))
            if spec.problem_id != problem_id:
                raise ValueError(f"{f}: problem_id {spec.problem_id!r} != requested {problem_id!r}")
            return spec
    raise FileNotFoundError(
        f"problem {problem_id!r} not found; searched {tried or 'no catalog paths'} "
        f"(set {ENV_VAR} or run from the repository)"
    )
