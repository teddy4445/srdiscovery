"""Declared physics systems of the RIED paper benchmarks (priors from its Table 2),
registered for the library's ``ukf`` and ``pinn`` reconstructors."""

import numpy as np

from srdiscovery.reconstruction.physics_models import SystemSpec, register_system

G = 9.81
RHO = 1.225


class _Pendulum(SystemSpec):
    def rhs(self, xp, d, s):
        return [d["omega"], -(G / s["L"]) * xp.sin(d["theta"]) - (s["c"] / s["m"]) * d["omega"]]


class _BallDrop(SystemSpec):
    def rhs(self, xp, d, s):
        return [-d["v"], G - s["Cd"] * RHO * np.pi * s["r"] ** 2 * d["v"] ** 2 / (2 * s["m"])]


_SPECS = {
    "ried_pendulum": _Pendulum("ried_pendulum", ("theta", "omega"), ("m", "L", "c"),
                               {"m": (0.1, 10), "L": (0.5, 5), "c": (0.01, 1.0)}),
    "ried_ball_drop": _BallDrop("ried_ball_drop", ("h", "v"), ("Cd", "m", "r"),
                                {"Cd": (0.1, 1.5), "m": (100, 1000), "r": (0.01, 2)}),
}



for _spec in _SPECS.values():
    register_system(_spec)
