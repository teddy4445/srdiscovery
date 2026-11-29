"""Delay / discrete-map / PDE simulators and the new field generators (audit gap 7)."""

import numpy as np
import pytest

from srdiscovery.dynamics.discrete import (
    DelaySimulator,
    DiscreteMapSimulator,
    PDE1DSimulator,
    spatial_derivatives,
)
from srdiscovery.enrichment import laplacian_2d
from srdiscovery.expressions import parse
from srdiscovery.expressions.models import EquationModel, EquationSystem
from srdiscovery.systems.generators import generate


def _sys(expr, form, exo=()):
    return EquationSystem(("x",), {"x": EquationModel(parse(expr), "x", ("x",) + exo,
                                                      model_form=form)},
                          model_form=form, exogenous=exo)


def test_logistic_map_matches_analytic_iterates():
    res = DiscreteMapSimulator().rollout(_sys("3.7 * x * (1 - x)", "discrete_map"), [0.2], 10)
    x = [0.2]
    for _ in range(10):
        x.append(3.7 * x[-1] * (1 - x[-1]))
    np.testing.assert_allclose(res.y[:, 0], x, rtol=1e-12)


def test_delayed_logistic_constant_history_first_interval():
    # for t < tau the lag equals the constant history h, so x(t) = x0 exp(r (1 - h) t)
    sys_ = _sys("x * (1 - x_lag)", "delay", ("x_lag",))
    t = np.linspace(0, 0.9, 10)
    res = DelaySimulator(tau=1.0, dt=0.001).rollout(sys_, [0.3], t)
    np.testing.assert_allclose(res.y[:, 0], 0.3 * np.exp(0.7 * t), rtol=1e-6)


def test_heat_stencil_conserves_mass_under_neumann():
    nx, dx = 32, 1 / 32
    grid = dx * (np.arange(nx) + 0.5)
    u0 = 1 + np.exp(-((grid - 0.3) / 0.1) ** 2)
    sys_ = EquationSystem(("u",), {"u": EquationModel(parse("0.1 * u_xx"), "u",
                                                      ("u", "u_x", "u_xx", "x"),
                                                      model_form="pde_rhs")},
                          model_form="pde_rhs", exogenous=("u_x", "u_xx", "x"))
    res = PDE1DSimulator(dx=dx, bc="neumann", grid=grid).rollout(sys_, u0, np.linspace(0, 1, 11))
    assert res.ok
    np.testing.assert_allclose(res.y.sum(1), u0.sum(), rtol=1e-8)


@pytest.mark.parametrize("bc", ["neumann", "dirichlet", "periodic"])
def test_spatial_derivatives_shapes(bc):
    U = np.random.default_rng(0).normal(size=(5, 16))
    ux, uxx = spatial_derivatives(U, 0.1, bc)
    assert ux.shape == uxx.shape == U.shape


def test_heat_2d_generator_is_exact_for_discrete_laplacian():
    g = generate("heat_2d", seed=0, n_runs=1, nt=401, t_max=0.1)
    o = g.observations
    n = g.metadata["n"]
    U = o.columns["u"].reshape(401, n, n)
    t = np.asarray(g.metadata["times"])
    ut = (U[2:] - U[:-2]) / (t[2:] - t[:-2])[:, None, None]
    lap = laplacian_2d(U[1:-1], g.metadata["dx"])
    rel = np.abs(ut - 0.1 * lap).max() / np.abs(ut).max()
    assert rel < 1e-3


@pytest.mark.parametrize("name", ["logistic_map", "delayed_logistic", "duffing",
                                  "capacitor_charging", "stefan_boltzmann", "beer_lambert"])
def test_generator_reference_reproduces_clean_data(name):
    from srdiscovery.expressions.evaluate import evaluate

    g = generate(name, seed=0)
    o = g.observations
    if o.layout == "tabular":
        (tgt, ref), = g.reference.items()
        pred = evaluate(ref, {k: o.columns[k] for k in o.columns if k != tgt})
        np.testing.assert_allclose(pred, o.columns[tgt], rtol=1e-12)
    elif g.metadata.get("model_form") == "discrete_map":
        x = o.columns["x"]
        for gid in np.unique(o.group_ids):
            xi = x[o.group_ids == gid]
            np.testing.assert_allclose(3.7 * xi[:-1] * (1 - xi[:-1]), xi[1:], rtol=1e-12)
    else:
        assert len(o) > 0 and g.reference
