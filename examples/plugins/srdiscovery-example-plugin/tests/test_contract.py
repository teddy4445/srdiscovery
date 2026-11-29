"""The plugin's own contract tests, using srdiscovery.testing."""

from srd_example_plugin import PCAReconstructor, RandomSamplingSearch

from srdiscovery.data import make_split
from srdiscovery.systems import load_problem
from srdiscovery.testing import check_engine_contract, check_reconstructor_contract


def test_engine_contract():
    check_engine_contract(RandomSamplingSearch())


def test_reconstructor_contract():
    g = load_problem("ode/damped_pendulum").generate(seed=0, n_trajectories=6, n_points=40)
    sp = make_split(g.observations, policy="grouped", seed=0)
    check_reconstructor_contract(PCAReconstructor, g.observations,
                                 sp.mask(g.observations, "train"),
                                 features=["theta", "omega"], n_components=1)
