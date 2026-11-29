"""Closure, diffusion-enrichment and study-axis integration for the session-3 workflows."""

import pytest

from srdiscovery.data import make_split
from srdiscovery.expressions import Grammar
from srdiscovery.search import SearchBudget
from srdiscovery.systems import load_problem
from srdiscovery.workflows.direct import SearchSettings


def test_diffusion_physldm_beats_real_only_at_four_frames():
    from srdiscovery.data.fields import fields_2d
    from srdiscovery.enrichment import EnrichmentPipeline
    from srdiscovery.workflows.generative_enrichment import run_generative_enrichment

    p = load_problem("pde/heat_2d")
    g = p.generate(seed=0)
    sp = make_split(g.observations, policy="grouped", fractions=p.split["fractions"], seed=1)
    st = SearchSettings(grammar=Grammar.from_dict(p.grammar),
                        budget=SearchBudget(max_generations=6, population_size=40), seed=2)
    lib = fields_2d(g.observations, ["u"], rows=sp.mask(g.observations, "train"))
    pipe = EnrichmentPipeline.fit(lib, dx=g.metadata["dx"], steps=200, seed=2)
    out = {}
    for arm in ("real_only", "generative_physics"):
        r = run_generative_enrichment(g.observations, sp, dx=g.metadata["dx"], n_frames=4, arm=arm,
                          pipeline=pipe, settings=st, reference=g.reference["u_t"],
                          reference_source="analytic", max_rows_per_part=600)
        out[arm] = {(m.metric, m.split): m.value for m in r.metrics}
        assert r.details["roles"]["train"] == "generator_library"
    assert out["generative_physics"][("measured_frames_preserved", "validation")] == 1.0
    assert out["generative_physics"][("nmse", "test")] < out["real_only"][("nmse", "test")]


def test_new_axes_validate_and_reject_misuse(tmp_path):
    from srdiscovery.experiments.spec import validate_study_dict

    ok = {"schema_version": 1, "study_id": "x", "seeds": [1], "workflow": "generative_enrichment",
          "matrix": {"problem": ["pde/heat_2d"], "enrichment": ["real_only", "generative_physics"],
                     "retained_frames": [2, 4]}}
    assert validate_study_dict(ok) == []
    bad = dict(ok, problem_overrides={"n_runs": 4})
    assert any("problem_overrides" in e for e in validate_study_dict(bad))


@pytest.mark.parametrize("pid", ["discrete/logistic_map", "delay/delayed_logistic"])
def test_runner_passes_model_form_to_dynamics(pid, tmp_path):
    from srdiscovery.experiments import run_study

    spec = ({"schema_version": 1, "study_id": "forms", "seeds": [1],
                                "matrix": {"problem": [pid]},
                                "budget": {"max_generations": 3, "population_size": 30}})
    man = run_study(spec, output_dir=tmp_path / "run")
    assert man.counts.get("completed") == 1
    eq = next((tmp_path / "run" / "trials").rglob("selected_equation.json")).read_text()
    form = "discrete_map" if "logistic_map" in pid else "delay"
    assert form in eq
