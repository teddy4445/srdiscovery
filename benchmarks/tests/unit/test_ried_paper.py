"""RIED paper completion: Table-2 systems, physics-model reconstructors,
noise protocol, appendix cost, representative masks, variant axis, recipe."""

import numpy as np
import pytest

from srdiscovery.data import make_split
from srdiscovery.data.masks import MaskSpec
from srdiscovery.expressions import Grammar, evaluate
from srdiscovery.reconstruction.physics_models import DeclaredPhysicsModel as RiedPhysicsModel
from srdiscovery.reconstruction.pinn import PINNReconstructor
from srdiscovery.reconstruction.ukf import UKFReconstructor
from srdiscovery.search import SearchBudget
from srdiscovery.systems import load_problem
from srdiscovery.systems.generators import generate
from srdiscovery.workflows.direct import SearchSettings
from srdiscovery.workflows.partial_observability import (
    backward_latent_elimination,
    representative_masks,
    run_partial_observability,
)

SYSTEMS = [("ried_ball_drop", {}), ("ried_damped_pendulum", {}), ("ried_collision", {}),
           ("ried_lorenz", {"component": "y"}), ("ried_logistic_map", {"regime": "chaotic"})]


@pytest.mark.parametrize("name,kw", SYSTEMS)
def test_reference_laws_reproduce_clean_data(name, kw):
    g = generate(name, seed=3, **kw)
    (tgt, ref), = g.reference.items()
    o = g.observations
    err = np.max(np.abs(evaluate(ref, o.bindings()) - o.columns[tgt]))
    assert err < 1e-9 * max(1.0, np.max(np.abs(o.columns[tgt])))


def test_paper_parameter_ranges_and_physics():
    b = generate("ried_ball_drop", seed=0, n_trajectories=40).observations.columns
    assert 100 <= b["m"].min() and b["m"].max() <= 1000 and 0.1 <= b["Cd"].min() <= 1.5
    assert 0.01 <= b["r"].min() and b["r"].max() <= 2
    first = np.arange(0, len(b["v"]), 64)
    assert np.all(b["v"][first] == 0) and np.all(b["h"] > 0)  # released from rest, pre-impact
    c = generate("ried_collision", seed=0).observations.columns
    p_in, p_out = c["m1"] * c["u1"] + c["m2"] * c["u2"], c["m1"] * c["v1"] + c["m2"] * c["v2"]
    assert np.allclose(p_in, p_out) and (c["u2"] < 0).all() and 0.1 <= c["e"].min()
    p = generate("ried_damped_pendulum", seed=0, n_trajectories=20).observations.columns
    th0 = p["theta"][np.arange(0, len(p["theta"]), 64)]
    assert (th0 >= np.pi / 6 - 1e-12).all() and (th0 <= np.pi / 2 + 1e-12).all()
    lm = generate("ried_logistic_map", seed=0, regime="chaotic", n_groups=10).observations
    assert (lm.columns["r"] >= 3.9).all()


def test_problem_yamls_load():
    for pid in ("ball_drop", "damped_pendulum", "collision", "lorenz_x", "logistic_stable"):
        p = load_problem(f"ried/{pid}")
        assert p.target and p.generator.startswith("ried_")


def test_physics_model_respects_mask():
    m = RiedPhysicsModel("ried_pendulum", ["L", "omega"])
    assert m.observed == ("theta",) and m.static == ("L",) and m.known_inputs == ("m", "c")
    assert m.default_prior["omega"] == 0.0 and 0.5 < m.default_prior["L"] < 5
    with pytest.raises(ValueError):
        RiedPhysicsModel("ried_pendulum", ["theta", "omega"])
    with pytest.raises(ValueError):
        RiedPhysicsModel("ried_ball_drop", ["rho"])


@pytest.mark.parametrize("gen,model,hidden", [("ried_ball_drop", "ried_ball_drop", "Cd"),
                                              ("ried_damped_pendulum", "ried_pendulum", "c"),
                                              ("ried_damped_pendulum", "ried_pendulum", "omega")])
def test_ukf_estimates_hidden_quantities(gen, model, hidden):
    g = generate(gen, seed=0, n_trajectories=8)
    obs, hid = MaskSpec(hidden, (hidden,)).apply(g.observations)
    rec = UKFReconstructor(model=model, model_options={"hidden": [hidden]}).fit(
        obs, np.ones(len(obs), bool))
    est = rec.latent_columns(obs)[f"ukf_{hidden}"]
    assert np.all(np.isfinite(est)) and np.corrcoef(est, hid[hidden])[0, 1] > 0.8


def test_generic_pinn_identifies_static_parameter_and_reloads():
    g = generate("ried_ball_drop", seed=0, n_trajectories=4, n_points=32)
    obs, hid = MaskSpec("Cd", ("Cd",)).apply(g.observations)
    rec = PINNReconstructor(model="ried_ball_drop", model_options={"hidden": ["Cd"]}, hidden=16,
                            steps=150, lr=0.02).fit(obs, np.ones(len(obs), bool))
    est = rec.latent_columns(obs)["pinn_Cd"]
    assert np.all(np.isfinite(est)) and np.all(est > 0)
    from srdiscovery.reconstruction import reconstructor_from_dict

    again = reconstructor_from_dict(rec.to_dict())
    assert again.model_options == {"hidden": ["Cd"]} and again.layers == rec.layers


def _settings(p, gens=4, pop=40):
    return SearchSettings(grammar=Grammar.from_dict(p.grammar),
                          budget=SearchBudget(max_generations=gens, population_size=pop), seed=1)


def test_noise_protocol_uses_clean_encoder_and_clean_test_targets():
    p = load_problem("ried/ball_drop")
    noisy = p.generate(seed=2, noise=0.05, noise_type="both_gaussian", n_trajectories=12,
                       n_points=16)
    clean = p.generate(seed=2, n_trajectories=12, n_points=16)
    sp = make_split(noisy.observations, policy="grouped", fractions=p.split["fractions"], seed=0)
    r = run_partial_observability(noisy.observations, sp, target="a", mask=MaskSpec("Cd", ("Cd",)),
                 reconstruction="ukf", reconstruction_options={"model": "ried_ball_drop"},
                 settings=_settings(p), clean_observations=clean.observations)
    assert r.details["noise_protocol"]["encoder_trained_on"] == "clean"
    assert "clean" in r.details["reconstruction"]["fitted_on"]
    with pytest.raises(ValueError):
        sub = clean.observations.subset(np.arange(len(clean.observations)) > 0)
        run_partial_observability(noisy.observations, sp, target="a", mask=MaskSpec("Cd", ("Cd",)),
                 settings=_settings(p), clean_observations=sub)


def test_appendix_cost_backward_elimination():
    p = load_problem("ried/collision")
    g = p.generate(seed=0, n_events=200)
    obs, _ = MaskSpec("v1", ("v1",)).apply(g.observations)
    rng = np.random.default_rng(0)
    from srdiscovery.data.schema import VariableSpec

    obs = obs.with_column(VariableSpec("z_noise", "input"), rng.normal(size=len(obs)),
                          origin="reconstructed")
    sp = make_split(obs, policy="grouped", fractions=p.split["fractions"], seed=0)
    sel = backward_latent_elimination(obs, sp, target="e", base_inputs=["u1", "u2", "v2"],
                                      latents=["z_noise"], settings=_settings(p), reps=1,
                                      cost="appendix")
    assert sel["cost"] == "appendix" and sel["required_improvement"] == 0.005
    assert sel["retained"] == []  # a pure-noise latent is never kept
    with pytest.raises(ValueError):
        backward_latent_elimination(obs, sp, target="e", base_inputs=["u1"], latents=["z_noise"],
                                    cost="aic")


def test_representative_masks_rank_by_normalised_damage():
    scores = {"a": {"mae": 0.1, "r2": 0.9, "ted": 1}, "b": {"mae": 0.2, "r2": 0.8, "ted": 2},
              "c": {"mae": 0.3, "r2": 0.7, "ted": 3}, "d": {"mae": 0.4, "r2": 0.1, "ted": 9}}
    r = representative_masks(scores)
    assert r["single_rank"] == ["a", "b", "c", "d"]
    assert r["pairs"]["lowest"] == ["a", "b"] and r["pairs"]["highest"] == ["c", "d"]
    assert r["triple"] == ["b", "c", "d"] and r["damage"]["a"] == 0 and r["damage"]["d"] == 1
    with pytest.raises(ValueError):
        representative_masks({"a": scores["a"], "b": scores["b"]})


def test_recorded_collision_masks_match_paper_table8():
    import json
    from pathlib import Path

    rec = json.loads((Path(__file__).resolve().parents[3]
                      / "benchmarks/papers/ried/representative_masks.json").read_text())
    col = rec["systems"]["ried/collision"]["pairs"]
    assert col == {"lowest": ["m1", "m2"], "central": ["u1", "u2"], "highest": ["v1", "v2"]}


def test_variant_axis_merges_and_validates():
    from srdiscovery.experiments.dispatch import workflow_options_for
    from srdiscovery.experiments.planner import plan_study
    from srdiscovery.experiments.spec import StudyValidationError, load_study

    base = {"schema_version": 1, "study_id": "v", "seeds": [1], "workflow": "partial_observability",
            "matrix": {"problem": ["ried/collision"], "observation": ["v1"],
                       "reconstruction": ["gaussian_mixture"], "variant": ["k4", "k8"]},
            "masks": {"v1": {"hidden": ["v1"]}},
            "workflow_options": {"partial_observability": {"reconstruction_options": {
                "gaussian_mixture": {"n_components": 2, "max_iter": 50}},
                "variants": {"k4": {"reconstruction_options": {"gaussian_mixture": {
                    "n_components": 4}}}, "k8": {}}}}}
    spec = load_study(base)
    assert len(plan_study(spec).trials) == 2
    o = workflow_options_for(spec, "partial_observability", {"variant": "k4"})
    assert o["reconstruction_options"]["gaussian_mixture"] == {"n_components": 4, "max_iter": 50}
    assert "variants" not in o
    bad = {**base, "matrix": {**base["matrix"], "variant": ["k4", "k99"]}}
    with pytest.raises(StudyValidationError):
        plan_study(load_study(bad))


def test_sindy_function_library_exports_exactly():
    pytest.importorskip("pysindy")
    from srdiscovery.plugins import registry
    from srdiscovery.search.protocol import SearchProblem

    rng = np.random.default_rng(0)
    x = rng.uniform(0.1, 3, 200)
    eng = registry.create_engine("sindy", {"functions": ["sin", "exp"], "thresholds": [0.1]})
    cs = eng.search(SearchProblem(train={"x": x}, y_train=2 * np.sin(x) + 0.5 * x * x,
                                  variables=("x",), target="y", grammar=Grammar()))
    assert max(cs.trace[0]["export_parity_max_abs"]) < 1e-9 and "sin" in cs.candidates[0].key
    with pytest.raises(ValueError):
        registry.create_engine("sindy", {"functions": ["tanh"]})


def test_ried_paper_recipe_plans():
    from srbench.reproduce import load_recipe

    from srdiscovery.experiments.planner import plan_study
    from srdiscovery.experiments.spec import load_study

    r = load_recipe("benchmarks/papers/ried", "reference")
    assert len(r["studies"]) == 20
    for st in r["studies"].values():
        assert plan_study(load_study(dict(st), profile="reference")).trials
