"""Graph builder and in-search dual objective (audit gap 8)."""

import numpy as np
import pytest

from srdiscovery.data import make_split
from srdiscovery.data.fields import fields_1d
from srdiscovery.expressions import Grammar, parse
from srdiscovery.graphs.builders import SpatiotemporalGraphBuilder
from srdiscovery.graphs.encoder import FrozenGraphEncoder, GraphAutoencoder
from srdiscovery.graphs.objectives import DualRepresentationObjective, node_features
from srdiscovery.search import SearchBudget
from srdiscovery.systems.generators import generate
from srdiscovery.workflows.direct import SearchSettings
from srdiscovery.workflows.graph import run_graph


@pytest.fixture(scope="module")
def heat():
    g = generate("heat_1d", seed=0, n_runs=2, nx=16, nt=21)
    o = g.observations
    rows = np.ones(len(o), bool)
    graph = SpatiotemporalGraphBuilder("x").build(o, rows)
    runs = fields_1d(o, ["u"], rows=rows)
    X = np.vstack([node_features(r.values["u"], g.metadata["dx"], "neumann") for r in runs])
    enc = GraphAutoencoder(steps=40, seed=0).fit(graph, X)
    return g, graph, runs, enc


def _obj(heat, **w):
    g, graph, runs, enc = heat
    weights = {"raw": 1.0, "derivative": 1.0, "node": 1.0, "mmd": 1.0, **w}
    return DualRepresentationObjective(runs, graph, enc, g.metadata["dx"], "neumann", weights)


def test_valid_law_beats_wrong_law_on_raw_and_graph_terms(heat):
    obj = _obj(heat)
    good, bad = obj.score(parse("0.1 * u_xx")), obj.score(parse("0.03 * u_xx"))
    for term in ("raw", "derivative", "node"):
        assert good.terms[term] < bad.terms[term]
    assert good.resources["simulator_calls"] == 2


def test_no_cross_run_edges_and_permutation_invariance(heat):
    g, graph, *_ = heat
    o = g.observations
    rr, cc = graph.adjacency.nonzero()
    assert np.all(graph.run[rr] == graph.run[cc])
    perm = np.random.default_rng(1).permutation(len(o))
    from srdiscovery.data.schema import ObservationSet

    o2 = ObservationSet(o.variables, {k: v[perm] for k, v in o.columns.items()},
                        o.sample_ids[perm], group_ids=o.group_ids[perm], layout=o.layout,
                        time=o.time, dataset_id=o.dataset_id)
    g2 = SpatiotemporalGraphBuilder("x").build(o2, np.ones(len(o2), bool))
    assert g2.fingerprint() == graph.fingerprint()


def test_graph_weights_change_ranking(heat):
    # a fits u_t better pointwise; b tracks the field better over a rollout
    a = parse("0.0953 * u_xx + 0.0729 * (u - 1) + 0.098 * u_x")
    b = parse("0.127 * u_xx + 0.0658 * (u - 1) + 0.0179 * u_x")
    tab = _obj(heat, raw=0.0, node=0.0, mmd=0.0)
    raw = _obj(heat, derivative=0.0, node=0.0, mmd=0.0)
    order = lambda o: o.score(a).total < o.score(b).total  # noqa: E731
    assert order(tab) != order(raw)


def test_encoder_roundtrip(heat):
    g, graph, runs, enc = heat
    X = np.vstack([node_features(r.values["u"], g.metadata["dx"], "neumann") for r in runs])
    enc2 = FrozenGraphEncoder.from_dict(enc.to_dict())
    np.testing.assert_allclose(enc2.encode(graph, X), enc.encode(graph, X))


def test_dual_objective_runs_inside_native_search():
    g = generate("heat_1d", seed=0, n_runs=4, nx=16, nt=21)
    sp = make_split(g.observations, policy="grouped",
                    fractions={"train": 0.5, "validation": 0.25, "test": 0.25}, seed=0)
    st = SearchSettings(grammar=Grammar.from_dict({"operators": {"add": 1, "mul": 1},
                                                   "max_depth": 3, "max_size": 7}),
                        budget=SearchBudget(max_generations=3, population_size=20), seed=1)
    r = run_graph(g.observations, sp, dx=g.metadata["dx"], bc="neumann", representation="dual",
                  encoder_options={"steps": 30}, settings=st, reference=g.reference["u"],
                  reference_source="analytic")
    assert r.details["simulator_calls"]["train_objective"] > 0
    assert r.candidate_sets["u"].coupling_mode == "in_search"
