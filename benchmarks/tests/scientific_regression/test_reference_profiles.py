"""Reference-profile recovery tests (minutes each). Run with ``--run-reference``.

Smoke budgets check mechanisms; these budgets check that the mechanisms recover
the planted laws. They run nightly (``.github/workflows/reproduce.yml``).
"""

import numpy as np
import pytest

from srdiscovery.data import make_split
from srdiscovery.expressions import Grammar
from srdiscovery.search import SearchBudget
from srdiscovery.systems import load_problem
from srdiscovery.workflows.direct import SearchSettings

pytestmark = pytest.mark.reference


def _st(p, gens, pop, seed=1):
    return SearchSettings(grammar=Grammar.from_dict(p.grammar),
                          budget=SearchBudget(max_generations=gens, population_size=pop),
                          seed=seed)


def _m(r, metric, split="test", target=None):
    for m in r.metrics:
        if m.metric == metric and m.split == split and (target is None or m.target == target):
            return m.value
    return None


def test_ried_ukf_arm_recovers_pendulum_law():
    from srdiscovery.data.masks import MaskSpec
    from srdiscovery.workflows.partial_observability import run_partial_observability

    p = load_problem("ode/damped_pendulum")
    g = p.generate(seed=0)
    sp = make_split(g.observations, policy="grouped", fractions=p.split["fractions"], seed=1)
    r2 = {}
    for arm, opts in (("full", {}), ("none", {}),
                      ("ukf", {"prior": {"L": 1.0}, "prior_std": {"L": 1.0}})):
        mask = MaskSpec("full", ()) if arm == "full" else MaskSpec("L", ("L",))
        r = run_partial_observability(g.observations, sp, target="alpha", mask=mask, reconstruction=arm,
                     reconstruction_options=opts, settings=_st(p, 40, 300),
                     reference=g.reference["alpha"], reference_source="analytic")
        r2[arm] = _m(r, "r2")
    # the UKF arm closes most of the gap between observed-only and full information
    assert r2["ukf"] - r2["none"] > 0.5 * (r2["full"] - r2["none"])


def test_ried_ukf_closes_gap_on_paper_ball_drop():
    """Paper ball drop (Table 2 ranges, 80 trajectories) with Cd hidden: averaged over
    three data seeds, the UKF arm with the declared drag model has higher held-out R²
    than observed-only SR (session-7 run: 0.577 vs 0.476; seed 0 alone reverses)."""
    from srdiscovery.data.masks import MaskSpec
    from srdiscovery.workflows.partial_observability import run_partial_observability

    p = load_problem("ried/ball_drop")
    r2 = {"none": [], "ukf": []}
    for seed in (0, 1, 2):
        g = p.generate(seed=seed)
        sp = make_split(g.observations, policy="grouped", fractions=p.split["fractions"],
                        seed=1)
        for arm in r2:
            r = run_partial_observability(g.observations, sp, target="a", mask=MaskSpec("Cd", ("Cd",)),
                         reconstruction=arm, reconstruction_options={"model": "ried_ball_drop"}
                         if arm == "ukf" else None, settings=_st(p, 30, 300, seed=seed),
                         reference=g.reference["a"], reference_source="analytic")
            r2[arm].append(_m(r, "r2"))
    assert np.mean(r2["ukf"]) > np.mean(r2["none"])


def test_graph_dual_recovers_heat_structure():
    from srdiscovery.workflows.graph import run_graph

    p = load_problem("pde/heat_1d")
    g = p.generate(seed=0, nx=24)
    sp = make_split(g.observations, policy="grouped", fractions=p.split["fractions"], seed=0)
    r = run_graph(g.observations, sp, dx=g.metadata["dx"], bc="neumann", representation="dual",
                  encoder_options={"steps": 100}, settings=_st(p, 15, 120),
                  reference=g.reference["u"], reference_source="analytic")
    assert _m(r, "structure_recovered") == 1.0


@pytest.mark.parametrize("system", ["sho", "beer_lambert"])
def test_graph_dual_recovers_trajectory_laws_among_distractors(system):
    """Table-to-graph systems with f1-f3, eta distractors and 1% Gaussian noise on every
    column: the dual (trajectory-graph) arm recovers the law (3/3 seeds in the session-6
    reference run)."""
    from srdiscovery.workflows.graph import run_graph

    p = load_problem(f"graph/{system}")
    g = p.generate(seed=0, noise=0.01, noise_type="all_gaussian")
    md = g.metadata
    sp = make_split(g.observations, policy="grouped", fractions=p.split["fractions"], seed=1)
    r = run_graph(g.observations, sp, dx=0.0, bc="periodic", representation="dual",
                  mode=md["graph_mode"], target=md["graph_target"],
                  features=md["graph_features"], settings=_st(p, 15, 100),
                  reference=g.reference[md["graph_target"]], reference_source="analytic",
                  encoder_options={"steps": 100})
    assert _m(r, "structure_recovered") == 1.0


@pytest.mark.xfail(strict=False, reason="known search limitation: native GP settles on the "
                   "-c*u local optimum for Burgers at this budget (benchmarks/docs/status.md)")
def test_graph_dual_recovers_burgers():
    from srdiscovery.workflows.graph import run_graph

    p = load_problem("pde/burgers_1d")
    g = p.generate(seed=0, nx=32)
    sp = make_split(g.observations, policy="grouped", fractions=p.split["fractions"], seed=0)
    r = run_graph(g.observations, sp, dx=g.metadata["dx"], bc="periodic", representation="dual",
                  encoder_options={"steps": 100}, settings=_st(p, 15, 120),
                  reference=g.reference["u"], reference_source="numerical")
    assert _m(r, "nmse", target="u_t") < 0.05


def test_diffusion_physldm_beats_real_only_at_two_frames():
    from srdiscovery.data.fields import fields_2d
    from srdiscovery.enrichment import EnrichmentPipeline
    from srdiscovery.workflows.generative_enrichment import run_generative_enrichment

    p = load_problem("pde/heat_2d")
    g = p.generate(seed=0, n_runs=32)
    sp = make_split(g.observations, policy="grouped", fractions=p.split["fractions"], seed=1)
    lib = fields_2d(g.observations, ["u"], rows=sp.mask(g.observations, "train"))
    pipe = EnrichmentPipeline.fit(lib, dx=g.metadata["dx"], steps=1500, hidden=128,
                                  n_triples=6000, seed=2)
    out = {}
    for arm in ("real_only", "interpolation", "generative_physics"):
        r = run_generative_enrichment(g.observations, sp, dx=g.metadata["dx"], n_frames=2, arm=arm,
                          pipeline=pipe, settings=_st(p, 10, 80, seed=2),
                          reference=g.reference["u_t"], reference_source="analytic")
        out[arm] = _m(r, "nmse")
    assert out["generative_physics"] < min(out["real_only"], out["interpolation"])


@pytest.mark.xfail(strict=False, reason="open: at 30x300 the lowest-complexity admissible "
                   "candidate rolls out worse than the calibrated Abaid baseline "
                   "(benchmarks/docs/status.md)")
def test_closure_beats_calibrated_abaid_baseline():
    from srdiscovery.workflows.closure import run_closure

    p = load_problem("ode/particle_interface_family")
    g = p.generate(seed=0)
    sp = make_split(g.observations, policy="grouped", fractions=p.split["fractions"], seed=3)
    r = run_closure(g.observations, sp, known=g.metadata["base_parameters"],
                    settings=_st(p, 30, 300), reference=g.reference["closure"],
                    reference_source="synthetic")
    disc = _m(r, "rollout_position_rmse", target="closure")
    base = _m(r, "rollout_position_rmse", target="closure:abaid_baseline")
    assert disc < base
    assert _m(r, "event_class_agreement", target="closure") >= _m(
        r, "event_class_agreement", target="closure:abaid_baseline")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scimed_recovers_exp_a_with_reference_gates(seed):
    from srdiscovery.workflows.feature_groups import (
        FeatureGroupSearchConfig,
        run_feature_group_search,
    )

    p = load_problem("scimed/exp_a")
    g = p.generate(seed=seed, noise=0.02)
    sp = make_split(g.observations, policy="random_rows", fractions=p.split["fractions"], seed=1)
    st = _st(p, 10, 300, seed=3)
    st.engine_options["parsimony"] = 0.02
    cfg = FeatureGroupSearchConfig.from_dict({"ga_runs": 5, "gate_rule": "t_test_or_consensus",
                                  "loss": "mse_mae_max",
                                  "lv": {"mode": "fallback", "enumeration": "exhaustive",
                                         "size_range": [5]}})
    r = run_feature_group_search(g.observations, sp, target="v", config=cfg, settings=st,
                   reference=g.reference["v"], reference_source="original")
    assert _m(r, "structure_recovered", target="v") == 1.0


def test_scimed_recovers_exp_b_through_feature_groups():
    from srdiscovery.workflows.feature_groups import (
        FeatureGroupSearchConfig,
        run_feature_group_search,
    )

    p = load_problem("scimed/exp_b")
    g = p.generate(seed=0, n_samples=2000)
    sp = make_split(g.observations, policy="random_rows", fractions=p.split["fractions"], seed=1)
    cfg = FeatureGroupSearchConfig.from_dict({
        "ga_runs": 3, "gate_rule": "t_test_or_consensus",
        "feature_groups": g.metadata["feature_groups"],
        "feature_selection": {"population": 8, "generations": 2, "folds": 3},
        "lv": {"mode": "fallback", "enumeration": "exhaustive", "size_range": [3, 5]}})
    r = run_feature_group_search(g.observations, sp, target="Cd", config=cfg, settings=_st(p, 10, 100, seed=3),
                   reference=g.reference["Cd"], reference_source="original")
    assert _m(r, "structure_recovered", target="Cd") == 1.0
