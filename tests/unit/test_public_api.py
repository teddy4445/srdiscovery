"""Top-level API: one entry point per capability, all returning FitResult."""

import numpy as np
import pytest

import srdiscovery
from srdiscovery.api import FitResult
from srdiscovery.sklearn import SymbolicRegressor
from srdiscovery.systems import load_problem

BUDGET = {"max_generations": 4, "population_size": 40}


def _table(n=120, seed=0):
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    return {"a": a, "b": b, "y": 2 * a + b}


def test_from_columns_roles_and_layout():
    obs = srdiscovery.ObservationSet.from_columns(
        {"run_id": ["r0"] * 3 + ["r1"] * 3, "t": [0, 1, 2] * 2, "x": np.arange(6.0),
         "label": ["p"] * 6}, states=["x"], group="run_id", time="t")
    assert obs.layout == "trajectory" and obs.ids_with_role("state") == ["x"]
    assert "label" not in obs.columns          # non-numeric columns are not inputs
    tab = srdiscovery.ObservationSet.from_columns(_table(), target="y")
    assert tab.ids_with_role("input") == ["a", "b"] and tab.layout == "tabular"
    with pytest.raises(KeyError):
        srdiscovery.ObservationSet.from_columns(_table(), target="nope")


def test_from_columns_accepts_pyarrow():
    import pyarrow as pa

    obs = srdiscovery.ObservationSet.from_columns(pa.table(_table()), target="y")
    assert len(obs) == 120


def test_feature_groups_api():
    rng = np.random.default_rng(1)
    d = rng.uniform(1, 2, 150)
    data = {"d": d, "r": d / 2, "noise": rng.normal(size=150), "y": 3 * d}
    res = srdiscovery.fit_feature_groups(data, target="y", feature_groups=[["d", "r"]],
                                         ga_runs=1, feature_selection={"population": 4,
                                                                       "generations": 1},
                                         budget=BUDGET, seed=0)
    assert isinstance(res, FitResult) and "gates" in res.details


def test_partial_observability_api_full_and_masked():
    ev = load_problem("events/two_body_collision").generate(seed=0, n_events=80).observations
    full = srdiscovery.fit_partial_observability(ev, target="v1", budget=BUDGET, seed=0)
    assert full.details["reconstruction"]["arm"] == "full"
    masked = srdiscovery.fit_partial_observability(
        ev, target="v1", hidden=["m1", "m2"], reconstruction="gaussian_mixture",
        side_information=["v2"], budget=BUDGET, seed=0)
    assert "z" in masked.details["reconstruction"]["latents"]
    assert not {"m1", "m2", "v2"} & set(masked.best_equation.variables)
    with pytest.raises(ValueError):
        srdiscovery.fit_partial_observability(ev, target="v1", reconstruction="ukf")


@pytest.mark.parametrize("mode", ["output", "activation"])
def test_distill_api(mode):
    kw = {"teacher_options": {"hidden": (3,), "epochs": 20}} if mode == "activation" else {}
    res = srdiscovery.distill(_table(), target="y", mode=mode, budget=BUDGET, seed=0, **kw)
    assert isinstance(res, FitResult)
    with pytest.raises(ValueError):
        srdiscovery.distill(_table(), target="y", mode="bogus")


def test_graph_api_tabular_defaults_features():
    res = srdiscovery.fit_graph(_table(), target="y", representation="dual", budget=BUDGET,
                                encoder_options={"hidden": 4, "embedding": 2, "steps": 10})
    assert res.details["features"] == ["a", "b"]


def test_enriched_api_interpolation_arm():
    gen = load_problem("pde/heat_2d").generate(seed=0, n_runs=8)
    res = srdiscovery.fit_enriched(gen.observations, dx=gen.metadata["dx"], arm="interpolation",
                                   fractions={"train": 0.5, "validation": 0.25, "test": 0.25},
                                   budget=BUDGET,
                                   grammar={"operators": {"add": 1, "mul": 1}, "max_depth": 3})
    assert res.details["arm"] == "interpolation"


def test_fit_result_exports():
    res = srdiscovery.fit(np.c_[_table()["a"], _table()["b"]], _table()["y"], budget=BUDGET)
    assert res.to_latex().startswith("y =")
    pytest.importorskip("sympy")
    assert res.to_sympy() is not None


def test_sklearn_estimator_contract():
    data = _table()
    X, y = np.c_[data["a"], data["b"]], data["y"]
    est = SymbolicRegressor(budget={"max_generations": 10, "population_size": 80},
                            random_state=0)
    assert est.get_params()["engine"] == "native_gp"
    with pytest.raises(RuntimeError):
        est.predict(X)
    assert est.fit(X, y) is est
    assert est.predict(X).shape == (len(y),) and est.score(X, y) > 0.9
    assert list(est.feature_names_in_) == ["x0", "x1"] and est.n_features_in_ == 2
    with pytest.raises(ValueError):
        est.predict(X[:, :1])
    est.set_params(random_state=1)
    assert est.random_state == 1


def test_sklearn_cross_val_and_clone():
    sk = pytest.importorskip("sklearn")
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_score

    data = _table()
    X, y = np.c_[data["a"], data["b"]], data["y"]
    est = SymbolicRegressor(budget=BUDGET, random_state=0)
    assert clone(est).get_params() == est.get_params()
    assert len(cross_val_score(est, X, y, cv=2)) == 2
    assert sk is not None


def test_graph_workflow_in_a_study_on_a_tabular_problem(tmp_path):
    """workflow_options.graph.mode: tabular lets a plain table use the graph workflow."""
    spec = {"schema_version": 1, "study_id": "graph-tabular", "seeds": [1], "workflow": "graph",
            "matrix": {"problem": ["algebraic/hooke"], "noise": [0.0], "engine": ["native_gp"],
                       "representation": ["dual"]},
            "budget": BUDGET,
            "workflow_options": {"graph": {"mode": "tabular", "encoder_options": {
                "hidden": 4, "embedding": 2, "steps": 10}}}}
    m = srdiscovery.run_study(spec, output_dir=tmp_path / "g")
    assert m.counts == {"completed": 1}
