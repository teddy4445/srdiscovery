"""Declared physics/observation models for model-based reconstructors (UKF, PINN).

A model names its state, which state components are static parameters, the
continuous-time dynamics, and the observation function. The reconstructor
may only use what the model declares plus the observed columns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PhysicsModel:
    name: str
    state: tuple[str, ...]          # augmented state (dynamic + static parameters)
    static: tuple[str, ...]         # components treated as constant per run
    observed: tuple[str, ...]       # observed columns (subset of state or extra inputs)
    known_inputs: tuple[str, ...]   # observed static inputs used by the dynamics
    constants: dict

    def f(self, x: np.ndarray, u: dict) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def h(self, x: np.ndarray) -> np.ndarray:
        return np.array([x[self.state.index(o)] for o in self.observed])


class DampedPendulumModel(PhysicsModel):
    """``theta' = omega``, ``omega' = -(g / L) sin(theta) - c omega``; ``L`` static, hidden."""

    def __init__(self, g: float = 9.81, observe_omega: bool = True):
        super().__init__("damped_pendulum", ("theta", "omega", "L"), ("L",),
                         ("theta", "omega") if observe_omega else ("theta",), ("c",),
                         {"g": g})

    def f(self, x, u):
        th, om, L = x
        L = max(L, 1e-3)
        return np.array([om, -(self.constants["g"] / L) * np.sin(th) - u["c"] * om, 0.0])


PHYSICS_MODELS = {"damped_pendulum": DampedPendulumModel}


@dataclass(frozen=True)
class SystemSpec:
    """A dynamical system declared for model-based reconstruction: dynamic states, static
    parameters with sampling ranges (used as priors) and ``rhs(xp, dynamic, statics)``
    written with an array namespace ``xp`` (NumPy or autograd)."""

    name: str
    dynamic: tuple[str, ...]
    static: tuple[str, ...]
    ranges: dict

    def rhs(self, xp, d: dict, s: dict) -> list:  # pragma: no cover - abstract
        raise NotImplementedError


SYSTEMS: dict[str, SystemSpec] = {}


def register_system(spec: SystemSpec) -> SystemSpec:
    """Register a declared system for the ``ukf`` and ``pinn`` reconstructors."""
    SYSTEMS[spec.name] = spec
    return spec


def get_system(name: str) -> SystemSpec:
    if name not in SYSTEMS:
        from ..plugins import load_extensions

        load_extensions()
    try:
        return SYSTEMS[name]
    except KeyError as exc:
        raise KeyError(f"unknown physics system {name!r}; registered: {sorted(SYSTEMS)}") from exc


def is_declared_system(name: str) -> bool:
    try:
        get_system(name)
        return True
    except KeyError:
        return False


class DeclaredPhysicsModel(PhysicsModel):
    """Model-based reconstructor view of a registered ``SystemSpec`` with the trial
    mask's ``hidden`` quantities: hidden statics become estimated state components,
    hidden dynamic states are estimated from the observed ones."""

    def __init__(self, system: str, hidden: list[str] | tuple[str, ...] = ()):
        spec = get_system(system)
        unknown = [h for h in hidden if h not in spec.dynamic + spec.static]
        if unknown:
            raise ValueError(f"{system}: cannot hide {unknown}")
        hs = tuple(h for h in spec.static if h in hidden)
        observed = tuple(d for d in spec.dynamic if d not in hidden)
        if not observed:
            raise ValueError(f"{system}: at least one dynamic state must be observed")
        super().__init__(system, spec.dynamic + hs, hs, observed,
                         tuple(s for s in spec.static if s not in hidden), {})
        object.__setattr__(self, "spec", spec)

    @property
    def default_prior(self) -> dict:
        """Static parameters: range midpoint; hidden dynamic states: 0 (both systems are
        released from rest)."""
        out = {s: 0.0 for s in self.spec.dynamic if s not in self.observed}
        return {**out, **{s: float(np.mean(self.spec.ranges[s])) for s in self.static}}

    @property
    def default_prior_std(self) -> dict:
        out = {s: 1e-3 for s in self.spec.dynamic if s not in self.observed}
        return {**out, **{s: float(np.ptp(self.spec.ranges[s]) / np.sqrt(12))
                          for s in self.static}}

    def f(self, x, u):
        vals = dict(zip(self.state, x))
        d = {k: vals[k] for k in self.spec.dynamic}
        s = {k: max(vals[k], 1e-6) if k in vals else u[k] for k in self.spec.static}
        out = self.spec.rhs(np, d, s)
        return np.array(out + [0.0] * len(self.static))

