"""Synthetic particle–interface fixture: event classes, retention time,
censoring and density-profile fit."""

import numpy as np
import pytest
from srbench.generators.closure_family import PARTICLE_CLASS_PARAMS, simulate_particle

from srdiscovery.dynamics.events import classify, fit_density_profile, process_trajectory
from srdiscovery.systems import load_problem


@pytest.fixture(scope="module")
def fixture():
    return load_problem("ode/particle_interface_synthetic").generate(seed=0, noise=0.01)


def test_density_profile_fit(fixture):
    probe = fixture.metadata["density_probe"]
    prof = fit_density_profile(np.array(probe["y"]), np.array(probe["rho"]))
    assert prof["href"] == pytest.approx(0.30, abs=1e-6) and prof["h"] == pytest.approx(0.04, rel=1e-4)


def test_event_classes_and_retention_time(fixture):
    base = fixture.metadata["base_parameters"]
    t = np.unique(fixture.observations.columns["t"])
    dt = float(t[1] - t[0])
    for tr, meta in zip(fixture.observations.trajectories(["y"]), fixture.metadata["trajectories"]):
        rec = process_trajectory(tr.t, tr.states["y"], href=0.30, h=0.04, trajectory_id=tr.group_id)
        assert rec.event_class == meta["expected_class"], (tr.group_id, rec)
        assert rec.status == "ok"
        # reference: same rules applied to the exact, densely sampled model velocity
        dense = np.linspace(0, t[-1], 20001)
        _, v, t_entry = simulate_particle({**base, **PARTICLE_CLASS_PARAMS[meta["expected_class"]]},
                                          dense)
        y_dense, _, _ = simulate_particle({**base, **PARTICLE_CLASS_PARAMS[meta["expected_class"]]},
                                          dense)
        inside = np.flatnonzero((y_dense >= 0.28) & (y_dense <= 0.32))
        truth = classify(dense, v, t0=float(dense[inside[0]]), v2=float(v[-1]))
        assert truth.event_class == meta["expected_class"]
        if truth.retention_time is not None:
            assert rec.retention_time == pytest.approx(truth.retention_time,
                                                       abs=max(0.01 * truth.retention_time, 2 * dt))
        else:
            assert rec.retention_time is None


def test_censored_trajectory_is_explicit():
    g = load_problem("ode/particle_interface_synthetic").generate(
        seed=0, classes=("minimum",), censor_last=True)
    tr = list(g.observations.trajectories(["y"]))[0]
    rec = process_trajectory(tr.t, tr.states["y"], href=0.30, h=0.04, tail_fraction=0.05)
    assert rec.status == "censored" and rec.retention_time is None and "recovery" in rec.reason


def test_no_entry_is_reported():
    t = np.linspace(0, 1, 101)
    rec = process_trajectory(t, 0.01 * t, href=0.3, h=0.04)
    assert rec.status == "no_entry"
