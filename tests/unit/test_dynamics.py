import numpy as np

from srdiscovery.data import finite_difference
from srdiscovery.dynamics import SimulationContext, Simulator
from srdiscovery.expressions import EquationModel, EquationSystem, parse


def system(rhs_x, rhs_v):
    return EquationSystem(("x", "v"), {
        "x": EquationModel(parse(rhs_x), "x", ("x", "v"), model_form="ode_rhs"),
        "v": EquationModel(parse(rhs_v), "v", ("x", "v"), model_form="ode_rhs"),
    })


def test_analytic_rollout():
    t = np.linspace(0, 6, 101)
    res = Simulator().rollout(system("v", "-4 * x"), SimulationContext([1.0, 0.0], t))
    assert res.ok
    np.testing.assert_allclose(res.y[:, 0], np.cos(2 * t), atol=1e-6)
    np.testing.assert_allclose(res.y[:, 1], -2 * np.sin(2 * t), atol=1e-6)


def test_divergence_is_tracked():
    t = np.linspace(0, 3, 50)
    res = Simulator().rollout(system("x * x", "v"), SimulationContext([1.0, 0.0], t,
                                                                         divergence_threshold=1e6))
    assert res.status == "diverged" and "exceeded" in res.reason
    assert np.isnan(res.y[-1]).all()


def test_nonfinite_rhs_is_tracked():
    t = np.linspace(0, 1, 20)
    res = Simulator().rollout(system("log(x)", "v"), SimulationContext([-1.0, 0.0], t))
    assert res.status == "nonfinite_rhs"


def test_finite_difference_accuracy():
    t = np.linspace(0, 1, 201)
    d = finite_difference(t, np.sin(3 * t))
    np.testing.assert_allclose(d, 3 * np.cos(3 * t), atol=1e-3)
