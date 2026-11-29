"""Benchmark-system tests for PINN-SR, the support/query protocol and the cylinder wake."""

import numpy as np
import pytest

from srdiscovery.data import make_split
from srdiscovery.expressions import Grammar, evaluate
from srdiscovery.search import SearchBudget
from srdiscovery.systems import load_problem
from srdiscovery.systems.generators import generate
from srdiscovery.workflows.direct import SearchSettings


def test_symbolic_pinn_recovers_sho_from_noisy_trajectories():
    from srdiscovery.workflows.graph import run_graph

    g = generate("graph_benchmark", seed=0, system="sho", distractors=False, noise=0.02,
                 base_parameters={"n_trajectories": 6, "n_points": 51})
    md = g.metadata
    sp = make_split(g.observations, policy="grouped",
                    fractions={"train": 0.5, "validation": 0.25, "test": 0.25}, seed=1)
    st = SearchSettings(engine="pinn_sr",
                        engine_options={"steps_data": 600, "steps_joint": 600,
                                        "parsimony": 0.01},
                        grammar=Grammar.from_dict({"operators": {"add": 1, "mul": 1}}),
                        budget=SearchBudget(), seed=0)
    r = run_graph(g.observations, sp, dx=0.0, bc="periodic", representation="tabular",
                  mode="trajectory", target="v", features=md["graph_features"], settings=st,
                  reference=g.reference["v"], reference_source="analytic", geometry=False)
    eq = r.model.equations["v"].expression
    assert eq.key().count("x") == 1 and "mul" in eq.key()
    coef = float(evaluate(eq, {"x": np.array([1.0])})[0])
    assert abs(coef + 4.0) < 0.2
    assert r.candidate_sets["v"].engine == "pinn_sr"
    assert r.details["pinn_sr"]["library_size"] == 6  # 1, v, x, v^2, vx, x^2


def test_planner_skips_engine_problem_pairs_excluded_by_study():
    from srdiscovery.experiments.planner import plan_study
    from srdiscovery.experiments.spec import load_study

    spec = load_study({"schema_version": 1, "study_id": "x", "seeds": [1], "workflow": "graph",
                       "matrix": {"problem": ["graph/hooke", "graph/sho"],
                                  "engine": ["native_gp", "pinn_sr"]},
                       "exclude": [{"engine": "pinn_sr", "problem": "graph/hooke"}]})
    assert len(plan_study(spec).trials) == 3


def test_logistic_support_query_protocol():
    from srdiscovery.data.masks import MaskSpec
    from srdiscovery.workflows.partial_observability import run_partial_observability

    p = load_problem("ried/logistic_stable")
    g = p.generate(seed=0, n_groups=16)
    sup = g.metadata["support_sample_ids"]
    o = g.observations
    assert len(sup) == len(o) // 2 and all("_support_" in s for s in sup)
    first_query = o.columns["x"][np.char.find(o.sample_ids.astype(str), "_query_00") >= 0]
    first_sup = o.columns["x"][np.char.find(o.sample_ids.astype(str), "_support_00") >= 0]
    assert not np.allclose(first_query, first_sup)  # same r, different initial states
    sp = make_split(o, policy="grouped", fractions=p.split["fractions"], seed=1)
    st = SearchSettings(grammar=Grammar.from_dict(p.grammar),
                        budget=SearchBudget(max_generations=4, population_size=40), seed=1)
    r = run_partial_observability(o, sp, target="x_next", mask=MaskSpec("r", ("r",)),
                 reconstruction="gaussian_mixture",
                 reconstruction_options={"n_components": 3, "max_iter": 30}, settings=st,
                 support_sample_ids=sup, forecast=g.metadata["forecast"])
    info = r.details["support_query"]
    assert info["query_rows"] == len(o) // 2 and info["static_latents_from_support"] == ["z"]
    fh = [m for m in r.metrics if m.metric == "forecast_horizon"]
    assert fh and 0 <= fh[0].value <= 40
    pooled = p.generate(seed=0, n_groups=4, protocol="pooled")
    assert "support_sample_ids" not in pooled.metadata


def test_mac_solver_projection_is_divergence_free_and_respects_obstacle():
    from srbench.generators.ns_obstacle import MACSolver

    S = MACSolver(32, 8, 4.0, 1.0, 0.1, 0.8, 0.002, 2e-3)
    for _ in range(20):
        S.step()
    assert np.abs(S.divergence()[S.fluid]).max() < 1e-10
    assert np.all(S.u[~S.u_open] == 0) and np.all(S.v[~S.v_open] == 0)
    assert np.allclose(S.u[:, 0], S.inflow)
    with pytest.raises(ValueError):
        MACSolver(8, 4, 4.0, 1.0, 0.1, 0.8, 0.002, 2e-3, advection="weno")


def test_obstacle_generator_and_track_rows():
    from srdiscovery.data.fields import fields_2d
    from srdiscovery.enrichment.tracks import get_track

    g = generate("navier_stokes_obstacle_2d", seed=0, n_runs=1, nx=64, ny=16, nt=5,
                 t_save=0.02, t_spinup=0.2)
    assert g.observations.columns["max_divergence"][0] < 1e-10
    tr = get_track("navier_stokes_obstacle")
    b = fields_2d(g.observations, list(tr.channels))
    F = {c: b.data[0, i] for i, c in enumerate(tr.channels)}
    rows = tr.rows(F, b.times, np.ones(len(b.times), bool),
                   {"nu": float(g.observations.columns["nu"][0])}, g.metadata["dx"], "all")
    _, r = rows[0]
    ok = np.isfinite(r["adv_x"])
    assert 0 < ok.sum() < ok.size  # cells next to the cylinder and edges are excluded
    F2 = tr.project({k: (v if k == "fluid" else v + 1.0) for k, v in F.items()}, b.times,
                    np.array([True, False, False, False, True]), {"nu": 0.01}, 0.0625)
    solid = F["fluid"][1] < 0.5
    assert np.all(F2["u"][1][solid] == 0) and abs(F2["p"][1][~solid].mean()) < 1e-12
