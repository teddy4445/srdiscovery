"""Output and activation distillation: partitions, targets, controls, frozen
symbolic layer, neuron order, failures and reload."""

import numpy as np
import pytest

import srdiscovery.workflows.distillation as dist
from srdiscovery.data import make_split
from srdiscovery.distillation import LinearHead, make_teacher
from srdiscovery.distillation.teachers import cross_fit_predictions
from srdiscovery.experiments.artifacts import load_discovery, write_discovery_artifacts
from srdiscovery.expressions import Grammar
from srdiscovery.search import SearchBudget
from srdiscovery.systems import load_problem
from srdiscovery.workflows.direct import SearchSettings

ST = SearchSettings(grammar=Grammar(operators={"add": 1, "sub": 1, "mul": 1}, max_depth=3),
                    budget=SearchBudget(max_generations=4, population_size=40), seed=3)


@pytest.fixture(scope="module")
def data():
    g = load_problem("algebraic/friedman1").generate(seed=0, noise=0.05, n_samples=240)
    return g.observations, make_split(g.observations, seed=1)


def capture(monkeypatch):
    calls = []
    real = dist.run_direct

    def spy(obs, split, **kw):
        calls.append((obs, split, kw))
        return real(obs, split, **kw)

    monkeypatch.setattr(dist, "run_direct", spy)
    return calls


def test_student_sees_teacher_training_predictions(data, monkeypatch):
    obs, sp = data
    calls = capture(monkeypatch)
    r = dist.run_output_distillation(obs, sp, target="y", settings=ST,
                                     config=dist.OutputDistillationConfig(
                                         teacher="knn", teacher_options={"k": 5, "weights": "uniform"}))
    inputs = obs.ids_with_role("input")
    tr, te = sp.mask(obs, "train"), sp.mask(obs, "test")
    X = np.column_stack([obs.columns[c] for c in inputs])
    teacher = make_teacher("knn", k=5, weights="uniform").fit(X[tr], obs.columns["y"][tr])
    student_obs, _, kw = calls[0]
    np.testing.assert_allclose(student_obs.columns["y__teacher"][tr], teacher.predict(X[tr]))
    np.testing.assert_array_equal(student_obs.columns["y__teacher"][te], obs.columns["y"][te])
    assert student_obs.lineage.origin("y__teacher") == "derived"
    direct_obs, direct_split, dkw = calls[1]
    assert direct_split is sp and dkw["settings"].budget == kw["settings"].budget
    assert direct_obs.fingerprint() == obs.fingerprint()
    assert r.details["degenerate_teacher_targets"] is False
    interp = dist.run_output_distillation(obs, sp, target="y", settings=ST, config=dist.OutputDistillationConfig(
        teacher="knn", teacher_options={"k": 5, "weights": "distance"}, run_direct_control=False))
    assert interp.details["degenerate_teacher_targets"] is True  # interpolating teacher flagged
    scopes = {(m.scope, m.target) for m in r.metrics if m.split == "test"}
    assert {("observed_label", "y"), ("teacher_fidelity", "y"), ("observed_label", "y:direct_sr"),
            ("teacher_fidelity", "y:direct_sr")} <= scopes


def test_cross_fit_targets_are_out_of_fold(data, monkeypatch):
    obs, sp = data
    calls = capture(monkeypatch)
    dist.run_output_distillation(obs, sp, target="y", settings=ST, config=dist.OutputDistillationConfig(
        teacher="poly_ridge", target_mode="cross_fit", run_direct_control=False))
    inputs = obs.ids_with_role("input")
    tr = sp.mask(obs, "train")
    X = np.column_stack([obs.columns[c] for c in inputs])
    from srdiscovery._seeding import derive_seed

    oof = cross_fit_predictions("poly_ridge", {}, X[tr], obs.columns["y"][tr], folds=5,
                                seed=derive_seed(ST.seed, "crossfit"))
    np.testing.assert_allclose(calls[0][0].columns["y__teacher"][tr], oof)
    insample = make_teacher("poly_ridge").fit(X[tr], obs.columns["y"][tr]).predict(X[tr])
    assert not np.allclose(oof, insample)


def test_activation_distillation_order_frozen_layer_and_reload(data, monkeypatch, tmp_path):
    obs, sp = data
    calls = capture(monkeypatch)
    cfg = dist.ActivationDistillationConfig(teacher_options={"hidden": (5, 3), "epochs": 40,
                                                             "lr": 0.01, "seed": 0},
                                            run_direct_control=True)
    r = dist.run_activation_distillation(obs, sp, target="y", settings=ST, config=cfg)
    model = r.model
    inputs = obs.ids_with_role("input")
    X = np.column_stack([obs.columns[c] for c in inputs])
    teacher = make_teacher("mlp", hidden=(5, 3), epochs=40, lr=0.01, seed=0).fit(
        X[sp.mask(obs, "train")], obs.columns["y"][sp.mask(obs, "train")])
    acts = teacher.hidden_activations(X)
    neuron_calls = [c for c in calls if c[2]["target"].startswith("h")]
    for obs_j, _, kw in neuron_calls:
        j = int(kw["target"][1:])
        np.testing.assert_allclose(obs_j.columns[kw["target"]], acts[:, j])
    assert [eq.target for eq in model.equations] == [f"h{j}" for j in range(acts.shape[1])]
    fp = model.equations_fingerprint()
    H = model.layer_outputs({c: obs.columns[c] for c in inputs})
    LinearHead.fit(H, obs.columns["y"])  # refitting a head never touches the equations
    assert model.equations_fingerprint() == fp
    assert r.details["symbolic_layer_frozen_during_head_fit"]
    write_discovery_artifacts(tmp_path / "a", r)
    loaded = load_discovery(tmp_path / "a")["model"]
    Xd = {c: obs.columns[c] for c in inputs}
    np.testing.assert_array_equal(loaded.evaluate(Xd), model.evaluate(Xd))
    metric_names = {m.metric for m in r.metrics}
    assert {"activation_fidelity_nmse", "teacher_fidelity_nmse", "complexity"} <= metric_names


def test_per_neuron_failures_are_recorded(data, monkeypatch):
    obs, sp = data
    real = dist.run_direct

    def flaky(o, s, **kw):
        if kw["target"] == "h1":
            raise FloatingPointError("injected neuron failure")
        return real(o, s, **kw)

    monkeypatch.setattr(dist, "run_direct", flaky)
    cfg = dist.ActivationDistillationConfig(teacher_options={"hidden": (4,), "epochs": 20,
                                                             "seed": 1}, run_direct_control=False)
    r = dist.run_activation_distillation(obs, sp, target="y", settings=ST, config=cfg)
    rec = {n["neuron"]: n for n in r.details["neurons"]}
    assert rec[1]["status"] == "failed" and "injected" in rec[1]["reason"]
    assert np.isfinite(r.model.evaluate({c: obs.columns[c] for c in r.model.variables})).all()


def test_random_forest_teacher_optional(data):
    pytest.importorskip("sklearn")
    obs, sp = data
    r = dist.run_output_distillation(obs, sp, target="y", settings=ST, config=dist.OutputDistillationConfig(
        teacher="random_forest", teacher_options={"n_estimators": 30}, run_direct_control=False))
    assert r.details["teacher"]["teacher_id"] == "random_forest"
    assert any(m.scope == "teacher_fidelity" for m in r.metrics)
