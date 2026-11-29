"""RIED reconstructors (UKF, PINN, gated encoder) and backward latent elimination."""

import numpy as np
import pytest

from srdiscovery.data import make_split
from srdiscovery.data.masks import MaskSpec
from srdiscovery.expressions import Grammar
from srdiscovery.reconstruction import (
    GatedStaticDynamicEncoder,
    PINNReconstructor,
    UKFReconstructor,
    reconstructor_from_dict,
)
from srdiscovery.search import SearchBudget
from srdiscovery.systems import load_problem
from srdiscovery.workflows.direct import SearchSettings
from srdiscovery.workflows.partial_observability import (
    DELTA_VARIANTS,
    backward_latent_elimination,
    run_partial_observability,
)


@pytest.fixture(scope="module")
def pend():
    p = load_problem("ode/damped_pendulum")
    g = p.generate(seed=0, n_trajectories=8, n_points=60)
    sp = make_split(g.observations, policy="grouped", seed=1)
    masked, _ = MaskSpec("L", ("L",)).apply(g.observations)
    return p, g, sp, masked


def test_ukf_recovers_static_length(pend):
    _, g, sp, obs = pend
    rec = UKFReconstructor(prior={"L": 1.0}, prior_std={"L": 1.0}).fit(obs, sp.mask(obs, "train"))
    col = rec.latent_columns(obs)["ukf_L"]
    last = [np.flatnonzero(obs.group_ids == gid)[-1] for gid in np.unique(obs.group_ids)]
    np.testing.assert_allclose(col[last], g.observations.columns["L"][last], atol=0.02)


def test_pinn_outputs_positive_length(pend):
    _, _, sp, obs = pend
    rec = PINNReconstructor(steps=40).fit(obs, sp.mask(obs, "train"))
    col = rec.latent_columns(obs)["pinn_L"]
    assert col.shape == (len(obs),) and np.all(col > 0)


def test_gated_encoder_reload_is_identical(pend):
    _, _, sp, obs = pend
    enc = GatedStaticDynamicEncoder(["theta", "omega", "c"], steps=30, seed=0).fit(
        obs, sp.mask(obs, "train"))
    enc2 = reconstructor_from_dict(enc.to_dict())
    a, b = enc.latent_columns(obs), enc2.latent_columns(obs)
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_allclose(a[k], b[k])
    assert set(enc.gates()) == {"zs0", "zs1", "zd0", "zd1"}


def test_delta_variants_are_named():
    assert DELTA_VARIANTS == {"loose": 0.05, "strict": 0.005}


def test_backward_elimination_drops_useless_latent(pend):
    p, g, sp, _ = pend
    o = g.observations
    rng = np.random.default_rng(0)
    o.columns["noise_latent"] = rng.normal(size=len(o))
    from srdiscovery.data.schema import VariableSpec

    o.variables.append(VariableSpec("noise_latent", "input"))
    st = SearchSettings(grammar=Grammar.from_dict(p.grammar),
                        budget=SearchBudget(max_generations=4, population_size=40), seed=3)
    sel = backward_latent_elimination(o, sp, target="alpha", base_inputs=["theta", "omega", "c"],
                                      latents=["L", "noise_latent"], settings=st,
                                      delta_variant="loose", reps=1)
    assert "noise_latent" not in sel["retained"]
    assert sel["delta"] == 0.05 and sel["evaluations"] >= 3


@pytest.mark.parametrize("arm,opts", [("ukf", {"prior": {"L": 1.0}, "prior_std": {"L": 1.0}}),
                                      ("gated_encoder", {"features": ["theta", "omega", "c"],
                                                         "steps": 30})])
def test_run_ried_new_arms(pend, arm, opts):
    p, g, sp, _ = pend
    st = SearchSettings(grammar=Grammar.from_dict(p.grammar),
                        budget=SearchBudget(max_generations=3, population_size=30), seed=2)
    r = run_partial_observability(g.observations, sp, target="alpha", mask=MaskSpec("L", ("L",)),
                 reconstruction=arm, reconstruction_options=opts, settings=st,
                 reference=g.reference["alpha"], reference_source="analytic")
    assert r.details["reconstruction"]["latents"]
    assert "L" not in r.model.variables
