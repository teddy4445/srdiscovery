"""RIED masks with GMM/HMM: availability boundary, training-only fitting,
latent provenance, transform reload and paired arms."""

import numpy as np
import pytest

from srdiscovery.data import make_split
from srdiscovery.data.masks import MaskSpec
from srdiscovery.experiments.artifacts import load_discovery, write_discovery_artifacts
from srdiscovery.expressions import Grammar
from srdiscovery.search import SearchBudget
from srdiscovery.search.native import genetic
from srdiscovery.systems import load_problem
from srdiscovery.workflows.direct import SearchSettings
from srdiscovery.workflows.partial_observability import (
    apply_model_transform,
    run_partial_observability,
)

ST = SearchSettings(grammar=Grammar(operators={"add": 1, "sub": 1, "mul": 1, "pdiv": 1},
                                    max_depth=4), budget=SearchBudget(max_generations=5,
                                                                      population_size=50), seed=1)


@pytest.fixture(scope="module")
def collision():
    g = load_problem("events/two_body_collision").generate(seed=0)
    return g, make_split(g.observations, policy="grouped", seed=2)


def spy_search(monkeypatch):
    seen = []
    real = genetic.GeneticProgramSearch.search

    def spy(self, problem, budget=None, **kw):
        seen.append(problem)
        return real(self, problem, budget, **kw)

    monkeypatch.setattr(genetic.GeneticProgramSearch, "search", spy)
    return seen


def test_mask_boundary_and_gmm_latent(collision, monkeypatch, tmp_path):
    g, sp = collision
    seen = spy_search(monkeypatch)
    mask = MaskSpec("both", ("m1", "m2"))
    r = run_partial_observability(g.observations, sp, target="v1", mask=mask, reconstruction="gaussian_mixture",
                 reconstruction_options={"n_components": 4}, side_information=["v2"], settings=ST,
                 reference=g.reference["v1"], reference_source="analytic")
    prob = seen[0]
    assert set(prob.variables) == {"u1", "u2", "z"}
    assert not {"m1", "m2", "v2"} & set(prob.train)
    av = r.details["availability"]
    assert av["hidden_from_search"] == ["m1", "m2"] and av["hidden_routed_to"] == "evaluation_only"
    assert av["side_information_reconstruction_only"] == ["v2"]
    fit = r.details["reconstruction"]["fit"]
    assert fit["n_rows"] == int(sp.mask(g.observations, "train").sum())
    assert r.details["reconstruction"]["features"] == ["u1", "u2", "v2"]
    rec = [m for m in r.metrics if m.metric == "structure_recovered"][0]
    assert rec.unavailable_reason is None  # reference evaluable via evaluation-only columns
    write_discovery_artifacts(tmp_path / "t", r)
    model = load_discovery(tmp_path / "t")["model"]
    observed, _ = mask.apply(g.observations)
    z = apply_model_transform(model, observed)["z"]
    from srdiscovery.reconstruction import GaussianMixtureReconstructor, add_latents

    rec_obj = GaussianMixtureReconstructor(features=["u1", "u2", "v2"], n_components=4)
    rec_obj.fit(observed, sp.mask(observed, "train"))
    with_lat, _ = add_latents(observed, rec_obj)
    np.testing.assert_allclose(z, with_lat.columns["z"])
    assert with_lat.lineage.origin("z") == "reconstructed"


def test_controls_and_target_protection(collision):
    g, sp = collision
    full = run_partial_observability(g.observations, sp, target="v1", mask=MaskSpec("both", ("m1", "m2")),
                    reconstruction="full", settings=ST)
    assert {"m1", "m2"} <= set(full.details["availability"]["search_variables"])
    obs_only = run_partial_observability(g.observations, sp, target="v1", mask=MaskSpec("both", ("m1", "m2")),
                        reconstruction="none", settings=ST)
    assert not {"m1", "m2"} & set(obs_only.details["availability"]["search_variables"])
    assert full.split is obs_only.split
    with pytest.raises(ValueError, match="target"):
        MaskSpec("bad", ("v1",)).apply(g.observations)
    with pytest.raises(ValueError, match="trajector"):
        run_partial_observability(g.observations, sp, target="v1", mask=MaskSpec("m", ("m1",)),
                 reconstruction="gaussian_hmm", settings=ST)


def test_hmm_on_pendulum_trajectories(monkeypatch):
    g = load_problem("ode/damped_pendulum").generate(seed=0, n_trajectories=9, n_points=60)
    sp = make_split(g.observations, policy="grouped", seed=1)
    seen = spy_search(monkeypatch)
    r = run_partial_observability(g.observations, sp, target="alpha", mask=MaskSpec("L", ("L",)),
                 reconstruction="gaussian_hmm",
                 reconstruction_options={"n_components": 3, "features": ["theta", "omega"],
                                         "max_iter": 30}, settings=ST,
                 reference=g.reference["alpha"], reference_source="analytic")
    assert "L" not in seen[0].train and "z" in seen[0].variables
    assert r.details["reconstruction"]["fit"]["n_sequences"] == len(sp.ids("train"))
    ted = [m.value for m in r.metrics if m.metric == "literal_ted"]
    assert ted and ted[0] >= 0
