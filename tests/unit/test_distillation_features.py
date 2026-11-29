"""Distillation papers: public tables, Feyn adapter, TPOT-XGBoost teacher,
response surfaces, recipes."""

import gzip

import numpy as np
import pytest

from srdiscovery.data import make_split
from srdiscovery.expressions import Grammar, parse
from srdiscovery.search import SearchBudget
from srdiscovery.search.protocol import SearchProblem
from srdiscovery.systems.tabular_files import dataset_path, tabular_available, tabular_file
from srdiscovery.workflows.direct import SearchSettings


def _write_pmlb(root, name, n=120, seed=0):
    rng = np.random.default_rng(seed)
    p = root / "pmlb" / name
    p.mkdir(parents=True)
    X = rng.uniform(1, 2, (n, 3))
    y = X[:, 0] * X[:, 1] + 0.1 * X[:, 2]
    with gzip.open(p / f"{name}.tsv.gz", "wt") as fh:
        fh.write("fixed acidity\t2nd-col\tc\ttarget\n")
        for row, t in zip(X, y):
            fh.write("\t".join(f"{v:.6f}" for v in [*row, t]) + "\n")


def test_tabular_file_loads_sanitises_and_caps(tmp_path, monkeypatch):
    monkeypatch.setenv("SRDISCOVERY_DATA_DIR", str(tmp_path))
    ok, reason = tabular_available({"dataset": "pmlb/demo", "manifest": "papers/x"})
    assert not ok and "srdiscovery fetch papers/x" in reason
    with pytest.raises(FileNotFoundError):
        tabular_file(seed=0, dataset="pmlb/demo")
    _write_pmlb(tmp_path, "demo")
    assert dataset_path("pmlb/demo").is_file()
    g = tabular_file(seed=0, dataset="pmlb/demo", max_rows=50)
    o = g.observations
    assert len(o) == 50 and o.ids_with_role("input") == ["fixed_acidity", "x_2nd_col", "c"]
    again = tabular_file(seed=0, dataset="pmlb/demo", max_rows=50).observations
    assert np.array_equal(o.sample_ids, again.sample_ids)
    with pytest.raises(ValueError):
        dataset_path("openml/8")


def test_response_surface_ranks_features_and_scores_students():
    from srdiscovery.data.schema import ObservationSet, VariableSpec
    from srdiscovery.workflows.distillation import response_surface

    rng = np.random.default_rng(0)
    cols = {"a": rng.uniform(0, 1, 200), "b": rng.uniform(0, 1, 200), "c": rng.uniform(0, 1, 200)}
    cols["y"] = 3 * cols["a"] + cols["b"]
    obs = ObservationSet([VariableSpec(k, "target" if k == "y" else "input") for k in cols],
                         cols, np.array([f"s{i}" for i in range(200)]))
    f = {"teacher": lambda b: 3 * b["a"] + b["b"], "student": lambda b: 3 * b["a"] + b["b"],
         "direct_sr": lambda b: 3 * b["a"]}
    rs = response_surface(f, obs, ["a", "b", "c"], np.ones(200, bool), n=5)
    assert rs["features"] == ["a", "b"] and np.array(rs["surfaces"]["teacher"]).shape == (5, 5)
    assert rs["nrmse_vs_teacher"]["student"] == 0 and rs["nrmse_vs_teacher"]["direct_sr"] > 0


def test_output_distillation_reports_response_surface(tmp_path):
    from srdiscovery.systems import load_problem
    from srdiscovery.workflows.distillation import (
        OutputDistillationConfig,
        run_output_distillation,
    )

    p = load_problem("algebraic/friedman1")
    g = p.generate(seed=0, n_samples=200)
    sp = make_split(g.observations, policy="random_rows", fractions=p.split["fractions"], seed=1)
    st = SearchSettings(grammar=Grammar.from_dict(p.grammar),
                        budget=SearchBudget(max_generations=3, population_size=30), seed=1)
    cfg = OutputDistillationConfig(teacher="knn", teacher_options={"k": 5},
                                   response_surface=True, response_surface_grid=6)
    r = run_output_distillation(g.observations, sp, target=p.target, config=cfg, settings=st)
    rs = r.details["response_surface"]
    assert set(rs["surfaces"]) == {"teacher", "student", "direct_sr"}
    assert {m.target for m in r.metrics if m.metric == "response_surface_nrmse"} == {
        p.target, f"{p.target}:direct_sr"}


class _FakeModel:
    def __init__(self, expr):
        self.expr = expr

    def sympify(self, signif=8):
        import sympy as sp

        return sp.sympify(self.expr)

    def predict(self, df):
        return 2.0 * df["v0"].to_numpy() * df["v1"].to_numpy() + np.tanh(df["v1"].to_numpy())


class _FakeQL:
    def __init__(self, seed):
        self.seed = seed

    def auto_run(self, df, **kw):
        assert list(df.columns) == ["v0", "v1", "target_out"]  # safe aliases, not raw names
        return [_FakeModel("2*v0*v1 + tanh(v1)"), _FakeModel("v0 + v1")]


def test_feyn_adapter_maps_aliases_back_and_verifies_export():
    pytest.importorskip("pandas")
    pytest.importorskip("sympy")
    from srdiscovery.search.adapters.feyn import FeynAdapter

    rng = np.random.default_rng(0)
    a, b = rng.uniform(1, 2, 50), rng.uniform(1, 2, 50)
    prob = SearchProblem(train={"fixed_acidity": a, "pH": b}, y_train=2 * a * b + np.tanh(b),
                         variables=("fixed_acidity", "pH"), target="y", grammar=Grammar())
    cs = FeynAdapter(qlattice_factory=_FakeQL).search(prob, SearchBudget(max_generations=2))
    best = cs.candidates[0]
    assert "fixed_acidity" in best.key and "tanh" in best.key and "v0" not in best.key
    assert cs.trace[0]["export_parity_max_abs"][0] < 1e-9 and cs.coupling_mode == "native_fit"
    with pytest.raises(ValueError):
        FeynAdapter(qlattice_factory=_FakeQL).search(prob, evaluator=object())


def test_feyn_live_run():
    pytest.importorskip("feyn")
    from srdiscovery.plugins import registry

    rng = np.random.default_rng(0)
    a, b = rng.uniform(1, 2, 200), rng.uniform(1, 2, 200)
    eng = registry.create_engine("feyn", {"max_complexity": 6})
    cs = eng.search(SearchProblem(train={"a_1": a, "b": b}, y_train=a * b, variables=("a_1", "b"),
                                  target="y", grammar=Grammar()),
                    SearchBudget(max_generations=2), seed=1)
    assert cs.candidates and max(cs.trace[0]["export_parity_max_abs"]) < 1e-3


def test_xgboost_tpot_teacher():
    pytest.importorskip("tpot")
    pytest.importorskip("xgboost")
    from srdiscovery.distillation.teachers import make_teacher

    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 2))
    y = X[:, 0] * X[:, 1]
    t = make_teacher("xgboost_tpot", max_time_mins=0.1, cv=3, early_stop=1).fit(X, y)
    assert np.corrcoef(t.predict(X), y)[0, 1] > 0.5
    assert "XGBRegressor" in t.describe()["fitted_pipeline"]


def test_operator_latex_templates_and_tanh_export():
    from srdiscovery.expressions.export import from_sympy, to_sympy
    from srdiscovery.expressions.operators import _REGISTRY

    for spec in _REGISTRY.values():
        spec.latex.format(*["a"] * spec.arity)
    pytest.importorskip("sympy")
    e = parse("tanh(x) * 2")
    assert from_sympy(to_sympy(e)).key() in (e.key(), parse("2 * tanh(x)").key())


