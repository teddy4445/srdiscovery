"""Closure, diffusion-enrichment and study-axis integration for the session-3 workflows."""


from srdiscovery.data import make_split
from srdiscovery.expressions import Grammar
from srdiscovery.search import SearchBudget
from srdiscovery.systems import load_problem
from srdiscovery.workflows.direct import SearchSettings


def test_closure_workflow_records_penalties_baseline_and_events():
    from srdiscovery.workflows.closure import run_closure

    p = load_problem("ode/particle_interface_family")
    g = p.generate(seed=0, per_level=2, n_points=401)
    sp = make_split(g.observations, policy="grouped", fractions=p.split["fractions"], seed=3)
    st = SearchSettings(grammar=Grammar.from_dict(p.grammar),
                        budget=SearchBudget(max_generations=2, population_size=30), seed=1)
    r = run_closure(g.observations, sp, known=g.metadata["base_parameters"], settings=st,
                    reference=g.reference["closure"], reference_source="synthetic",
                    max_train_calibration=1)
    targets = {m.target for m in r.metrics}
    assert r.kind == "closure"
    assert "closure:abaid_baseline" in targets and "abaid_baseline" in r.details["rollouts"]
    assert any(m.metric == "event_class_agreement" for m in r.metrics)
    terms = r.candidate_sets["closure"].candidates[0].train.terms
    assert {"P_dim", "P_far", "P_hom", "P_diss"} <= set(terms)
