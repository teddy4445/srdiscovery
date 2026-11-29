"""Table-to-graph completion: ten systems, general dual objective, physics
regularisers, noise families, train-fraction axis, landscape/diagnostic reports."""

from collections import defaultdict

import numpy as np
import pytest
from srbench.generators.graph_systems import DISTRACTORS, GRAPH_SYSTEMS

from srdiscovery.data import make_split
from srdiscovery.data.fields import fields_1d
from srdiscovery.data.split import subsample_train
from srdiscovery.dynamics.discrete import PDE1DSimulator
from srdiscovery.experiments.report import diagnostics, landscapes
from srdiscovery.experiments.spec import validate_study_dict
from srdiscovery.expressions import Grammar, evaluate, parse
from srdiscovery.graphs.encoder import GraphAutoencoder
from srdiscovery.graphs.general import (
    GeneralDualObjective,
    chain_graph,
    knn_graph,
    latent_geometry,
    series_batch,
    simulate_batch,
    symmetry_violation,
)
from srdiscovery.graphs.objectives import DualRepresentationObjective, boundary_mask, pde_system
from srdiscovery.search import SearchBudget
from srdiscovery.systems.catalog import NOISE_TYPES, add_noise_family, load_problem
from srdiscovery.systems.generators import generate
from srdiscovery.workflows.direct import SearchSettings
from srdiscovery.workflows.graph import add_pde_columns, run_graph

SMALL = {"heat": {"n_runs": 3, "nx": 16, "nt": 21}, "burgers": {"n_runs": 2, "nx": 32, "nt": 21}}


@pytest.mark.parametrize("system", sorted(GRAPH_SYSTEMS))
def test_ten_systems_carry_distractors_and_a_consistent_reference(system):
    g = generate("graph_benchmark", seed=0, system=system,
                 base_parameters=SMALL.get(system, {}))
    obs, md = g.observations, g.metadata
    for d in DISTRACTORS:
        assert obs.var(d).role == "input"
    assert md["graph_mode"] == GRAPH_SYSTEMS[system]["mode"]
    tgt = md["graph_target"]
    ref = g.reference[tgt]
    if md["graph_mode"] == "tabular":
        pred = evaluate(ref, obs.bindings())
        assert np.max(np.abs(pred - obs.columns[tgt])) < 1e-6 * np.max(np.abs(obs.columns[tgt]))
    elif md["graph_mode"] == "trajectory":
        b = series_batch(obs, tgt, md["graph_features"], np.ones(len(obs), bool))
        Sh, ok = simulate_batch(ref, b, tgt)
        assert ok
        nmse = np.mean((Sh - b.S) ** 2) / np.var(b.S)
        assert nmse < 0.05, nmse  # teacher-forced lag / interpolated inputs: small error
    else:
        o = add_pde_columns(obs, md["dx"], md["bc"])
        pred = evaluate(ref, o.bindings(["u", "u_x", "u_xx"]))
        ut = o.columns["u_t"]
        assert np.mean((pred - ut) ** 2) / np.var(ut) < 0.05


def test_distractors_follow_paper_forms_per_run():
    g = generate("graph_benchmark", seed=1, system="capacitance")
    o = g.observations
    m = o.group_ids == o.group_ids[0]
    t, f1, f2, f3 = (o.columns[k][m] for k in ("t", "f1", "f2", "f3"))
    amp = np.sqrt(f1 ** 2 + f2 ** 2)
    assert np.allclose(amp, amp[0]) and 0.5 <= amp[0] <= 2
    coef = np.polyfit(t, f3, 2)
    assert 0.5 <= coef[0] <= 2 and 0.1 <= coef[1] <= 2 and 0 <= coef[2] <= 2 * np.pi
    assert abs(np.mean(o.columns["eta"])) < 0.15


def test_graph_problem_yamls_load():
    for s in GRAPH_SYSTEMS:
        p = load_problem(f"graph/{s}")
        assert p.generator == "graph_benchmark" and p.parameters["system"] == s


def test_feature_graphs_are_symmetric_and_chain_pairs_follow_time():
    X = np.random.default_rng(0).normal(size=(50, 3))
    g = knn_graph(X, np.arange(50), k=4)
    A = g.adjacency.toarray()
    assert np.allclose(A, A.T) and A.diagonal().sum() == 0 and (A.sum(1) >= 4).all()
    runs = np.repeat([0, 1], 5)
    c = chain_graph(runs, np.arange(10))
    ia, ib = c.temporal_pairs()
    assert list(ia) == [0, 1, 2, 3, 5, 6, 7, 8] and list(ib - ia) == [1] * 8
    assert c.adjacency[4, 5] == 0  # no edge across runs
    assert np.allclose(c.normalized().toarray(), c.normalized().toarray().T)


def test_symmetry_violation_detects_broken_invariances():
    rng = np.random.default_rng(0)
    b = {"x": rng.normal(size=200), "t": np.linspace(0, 1, 200)}
    assert symmetry_violation(parse("x * x * x"), b, [{"kind": "odd", "variable": "x"}]) < 1e-12
    assert symmetry_violation(parse("x + 1"), b, [{"kind": "odd", "variable": "x"}]) > 0.5
    assert symmetry_violation(parse("x * x"), b, [{"kind": "even", "variable": "x"}]) < 1e-12
    assert symmetry_violation(parse("x * t"), b, [{"kind": "time_shift", "variable": "t"}]) > 0
    assert symmetry_violation(parse("x"), b, [{"kind": "time_shift", "variable": "t"}]) == 0
    assert symmetry_violation(parse("x"), b, []) is None
    with pytest.raises(ValueError):
        symmetry_violation(parse("x"), b, [{"kind": "rotation", "variable": "x"}])


@pytest.fixture(scope="module")
def cap():
    g = generate("graph_benchmark", seed=0, system="capacitance",
                 base_parameters={"n_trajectories": 6, "n_points": 51})
    o, md = g.observations, g.metadata
    rows = np.ones(len(o), bool)
    b = series_batch(o, "V", md["graph_features"], rows)
    graph = chain_graph(np.repeat(np.arange(len(b.runs)), len(b.t)),
                        np.arange(b.S.size))
    X = np.column_stack([b.S.ravel(), b.dS.ravel()] + [b.Z[f].ravel()
                                                       for f in md["graph_features"]])
    enc = GraphAutoencoder(steps=30, seed=0).fit(graph, X)
    return g, b, graph, enc


def test_general_dual_objective_prefers_the_law_and_reports_all_terms(cap):
    g, b, graph, enc = cap
    w = {"raw": 1, "derivative": 1, "node": 1, "mmd": 1, "symm": 1, "bc": 1, "constants": 0.01}
    obj = GeneralDualObjective("trajectory", graph, enc, g.metadata["graph_features"], "V", w,
                               batch=b, symmetries=[{"kind": "odd", "variable": "i"}])
    good, bad = obj.score(parse("i / C")), obj.score(parse("0.5 * i / C"))
    for term in ("raw", "derivative", "node", "bc", "symm"):
        assert term in good.terms
    assert good.terms["raw"] < bad.terms["raw"] and good.terms["bc"] <= bad.terms["bc"]
    assert good.total < bad.total
    assert bad.terms["constants"] == 1.0 and good.terms["constants"] == 0.0
    assert obj.score(parse("V * V * V * V * 1000")).status in ("diverged", "valid")
    assert obj.simulator_calls >= 2


def test_tabular_general_objective_and_constants_penalty():
    g = generate("graph_benchmark", seed=0, system="hooke", base_parameters={"n_samples": 120})
    o, md = g.observations, g.metadata
    feats = md["graph_features"]
    b = o.bindings(feats)
    graph = knn_graph(np.column_stack([b[f] for f in feats]), o.sample_ids)
    obj = GeneralDualObjective("tabular", graph, None, feats, "force",
                               {"raw": 1.0, "constants": 0.5}, bindings=b, y=o.columns["force"])
    a, c = obj.score(parse("-(k * x)")), obj.score(parse("-(k * x) + 0.0"))
    assert a.terms["raw"] < 1e-12 and c.total > a.total


def test_pde_objective_symmetry_bc_and_distractor_fields():
    g = generate("graph_benchmark", seed=0, system="heat", base_parameters=SMALL["heat"])
    o = add_pde_columns(g.observations, g.metadata["dx"], "neumann")
    runs = fields_1d(o, ["u", *DISTRACTORS])
    w = {"raw": 1, "derivative": 1, "symm": 1, "bc": 1}
    obj = DualRepresentationObjective(runs, None, None, g.metadata["dx"], "neumann", w,
                                      extra=DISTRACTORS,
                                      symmetries=[{"kind": "even", "variable": "u_x"}])
    good = obj.score(parse("0.1 * u_xx"))
    asym = obj.score(parse("0.1 * u_xx + 0.05 * u_x"))
    dist = obj.score(parse("0.1 * u_xx + 0.05 * f1"))
    assert good.terms["symm"] == 0 and asym.terms["symm"] > 0
    assert good.terms["bc"] < dist.terms["bc"] and good.total < dist.total
    m = boundary_mask((5, 4), 0.4)
    assert m[:, 0].all() and m[:2].all() and not m[3, 1]


def test_pde_rollout_uses_exogenous_fields_and_rhs_budget():
    xg = np.linspace(0, 1, 8, endpoint=False)
    t = np.linspace(0, 1, 11)
    F = np.ones((11, 8)) * t[:, None]
    sim = PDE1DSimulator(dx=1 / 8, bc="periodic", grid=xg)
    res = sim.rollout(pde_system(parse("F"), ("F",)), np.zeros(8), t, {"F": F})
    assert res.ok and np.allclose(res.y[-1], 0.5, atol=1e-6)
    stiff = PDE1DSimulator(dx=1 / 8, bc="periodic", grid=xg, max_rhs_evals=50)
    r2 = stiff.rollout(pde_system(parse("100 * u_xx")), np.sin(2 * np.pi * xg), t)
    assert r2.status == "budget_exceeded" and not r2.ok


@pytest.mark.parametrize("family", ["gaussian", "student_t", "impulsive", "drift"])
def test_noise_families_touch_inputs_targets_and_states(family):
    g = generate("graph_benchmark", seed=0, system="sho", distractors=False)
    n = add_noise_family(g, 0.05, seed=3, family=family)
    for c in ("x", "v"):
        d = n.observations.columns[c] - g.observations.columns[c]
        assert np.std(d) > 0
    assert n.metadata["added_noise"]["model"] == family
    assert f"all_{family}" in NOISE_TYPES


def test_noise_family_shapes():
    g = generate("graph_benchmark", seed=0, system="hooke", distractors=False,
                 base_parameters={"n_samples": 4000})
    s = np.std(g.observations.columns["k"])
    d = {f: add_noise_family(g, 0.1, seed=1, family=f).observations.columns["k"]
         - g.observations.columns["k"] for f in ("gaussian", "student_t", "impulsive", "drift")}
    kurt = {f: np.mean(v ** 4) / np.mean(v ** 2) ** 2 for f, v in d.items()}
    assert abs(np.std(d["student_t"]) / (0.1 * s) - 1) < 0.35
    assert kurt["student_t"] > kurt["gaussian"] + 1 and kurt["impulsive"] > kurt["gaussian"] + 5
    half = len(d["drift"]) // 2
    assert np.mean(d["drift"][half:]) > np.mean(d["drift"][:half]) + 0.03 * s
    with pytest.raises(ValueError):
        add_noise_family(g, 0.1, seed=1, family="pink")


def test_subsample_train_is_nested_and_keeps_evaluation_units():
    g = generate("graph_benchmark", seed=0, system="sho")
    sp = make_split(g.observations, policy="grouped",
                    fractions={"train": 0.6, "validation": 0.2, "test": 0.2}, seed=1)
    a = subsample_train(sp, 0.25, seed=9)
    b = subsample_train(sp, 0.5, seed=9)
    assert set(a.ids("train")) <= set(b.ids("train")) <= set(sp.ids("train"))
    assert a.ids("test") == sp.ids("test") and a.ids("validation") == sp.ids("validation")
    assert len(a.ids("train")) == round(0.25 * len(sp.ids("train")))
    assert subsample_train(sp, 1.0, seed=9) is sp
    assert subsample_train(sp, 0.25, seed=9) == a
    a.check_covers(g.observations)
    with pytest.raises(ValueError):
        subsample_train(sp, 0.0, seed=1)


def test_train_fraction_axis_validation():
    base = {"schema_version": 1, "study_id": "x", "problem": "graph/sho", "seeds": [1],
            "matrix": {"engine": ["native_gp"]}}
    ok = {**base, "matrix": {"engine": ["native_gp"], "train_fraction": [0.5, 1.0]}}
    bad = {**base, "matrix": {"engine": ["native_gp"], "train_fraction": [0.0, 1.5]}}
    assert validate_study_dict(ok) == []
    assert len([e for e in validate_study_dict(bad) if "train_fraction" in e]) == 2


def test_latent_geometry_separates_clusters():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.1, (40, 2)), rng.normal(5, 0.1, (40, 2))])
    lab = np.repeat([0, 1], 40)
    g = knn_graph(X, np.arange(80), k=4)
    enc = GraphAutoencoder(steps=20, seed=0, embedding=2).fit(g, X)
    geo = latent_geometry(g, X, enc, lab)
    assert geo["raw"]["silhouette"] > 0.9
    assert set(geo["latent"]) == {"compactness", "silhouette"}
    assert latent_geometry(g, X, enc, np.zeros(80))["raw"]["silhouette"] is None


def _m(metric, scope, value):
    return {"metric": metric, "scope": scope, "split": "test", "value": value, "target": "y"}


def test_landscape_and_diagnostics_tables():
    trials, by = [], defaultdict(list)
    i = 0
    for rep in ("tabular", "dual"):
        for nz in (0.0, 0.05):
            for tf in (0.5, 1.0):
                for seed in (1, 2):
                    tid = f"t{i}"
                    i += 1
                    trials.append({"trial_id": tid, "status": "completed" if tid != "t0"
                                   else "failed", "cond_representation": rep,
                                   "cond_noise": nz, "cond_train_fraction": tf})
                    by[tid] += [_m("nmse", "observed_label", nz + (1 - tf) + seed / 100),
                                _m("symmetry_violation", "physical_consistency", 0.0)]
    cols = ["cond_noise", "cond_representation", "cond_train_fraction"]
    axes, table = landscapes(trials, by, cols)
    assert axes == ("noise", "train_fraction")
    header, rows = table[0], table[1:]
    assert header[-2:] == ["0.5", "1.0"] and len(rows) == 4
    tab0 = next(r for r in rows if r[0] == "tabular" and r[1] == 0.0)
    assert tab0[-2] == pytest.approx(0.52) and tab0[-1] == pytest.approx(0.015)
    diag = diagnostics(trials, by, cols)
    assert len(diag) == 8 and all(r[3] == 0.0 for r in diag)
    assert landscapes(trials[:1], by, cols) == (None, [])


@pytest.mark.parametrize("system,rep", [("hooke", "dual"), ("capacitance", "dual"),
                                        ("capacitance", "tabular")])
def test_run_graph_general_modes_end_to_end(system, rep):
    g = generate("graph_benchmark", seed=0, system=system,
                 base_parameters={"hooke": {"n_samples": 150},
                                  "capacitance": {"n_trajectories": 6, "n_points": 41}}[system])
    md = g.metadata
    pol = "random_rows" if md["graph_mode"] == "tabular" else "grouped"
    sp = make_split(g.observations, policy=pol,
                    fractions={"train": 0.5, "validation": 0.25, "test": 0.25}, seed=1)
    st = SearchSettings(grammar=Grammar.from_dict({"operators": {"add": 1, "sub": 1, "mul": 1,
                                                                 "pdiv": 1}, "max_size": 9}),
                        budget=SearchBudget(max_generations=4, population_size=40), seed=0)
    r = run_graph(g.observations, sp, dx=0.0, bc="periodic", representation=rep,
                  mode=md["graph_mode"], target=md["graph_target"],
                  features=md["graph_features"], settings=st,
                  reference=g.reference[md["graph_target"]], reference_source="gt",
                  symmetries=[{"kind": "time_shift", "variable": "f3"}],
                  encoder_options={"steps": 20})
    names = {m.metric for m in r.metrics}
    assert {"symmetry_violation", "compactness_raw", "compactness_latent",
            "silhouette_latent", "structure_recovered"} <= names
    if md["graph_mode"] == "trajectory":
        assert {"rollout_nmse", "bc_ic_residual"} <= names
    assert r.details["mode"] == md["graph_mode"] and r.details["encoder"]["frozen"]
    if rep == "dual":
        assert r.candidate_sets[md["graph_target"]].coupling_mode == "in_search"


def test_engines_without_custom_objectives_fall_back_to_selection_only():
    from srdiscovery.search.protocol import BackendCapabilities
    from srdiscovery.workflows.graph import _coupled

    class Stub:
        def __init__(self, modes):
            self.modes = modes

        def capabilities(self):
            return BackendCapabilities("stub", "0", coupling_modes=self.modes)

    obj = object()
    for modes, want, passes in ((("native_fit",), "selection_only", False),
                                (("native_fit", "rerank"), "rerank", True),
                                (("native_fit", "in_search"), "in_search", True)):
        d = {}
        assert (_coupled(Stub(modes), obj, d) is obj) == passes
        assert d["graph_coupling"] == want
    d = {}
    assert _coupled(Stub(("native_fit",)), None, d) is None and d["graph_coupling"] == "none"
