"""New workflows through the study runner: SciMED knowledge axis, RIED arms,
distillation teacher axis, LLM objective arm (replay) and paired statistics."""


import pytest
from conftest import write_study

from srdiscovery.evaluation.statistics import compare_arms
from srdiscovery.experiments import StudyValidationError, load_study, plan_study, run_study
from srdiscovery.experiments.store import read_json, read_parquet

TINY = {"max_generations": 4, "population_size": 40}


def test_knowledge_all_expands_to_32_trials(tmp_path):
    spec = load_study(write_study(tmp_path / "s.yaml", seeds=[1], workflow="feature_group_search",
                                  matrix={"problem": ["algebraic/settling_sphere_stokes"],
                                          "knowledge": "all"}))
    plan = plan_study(spec)
    assert len(plan.trials) == 32 and len(plan.data_conditions) == 1
    assert len({t.condition["knowledge"] for t in plan.trials}) == 32


def test_axis_requires_matching_workflow(tmp_path):
    spec = load_study(write_study(tmp_path / "s.yaml", matrix={
        "problem": ["algebraic/hooke"], "knowledge": ["11111"]}))
    with pytest.raises(StudyValidationError, match="applies only"):
        plan_study(spec)
    with pytest.raises(StudyValidationError, match="neither 'full'"):
        load_study(write_study(tmp_path / "s2.yaml", workflow="partial_observability", matrix={
            "problem": ["events/two_body_collision"], "observation": ["nope"]}))
    spec = load_study(write_study(tmp_path / "s3.yaml", workflow="partial_observability", seeds=[1], matrix={
        "problem": ["events/two_body_collision"], "observation": ["full", "m"],
        "reconstruction": ["none", "gaussian_mixture"]}, masks={"m": {"hidden": ["m1"]}}))
    with pytest.raises(StudyValidationError, match="meaningless"):
        plan_study(spec)


def test_ried_study_pairs_arms(tmp_path):
    spec = load_study(write_study(
        tmp_path / "s.yaml", seeds=[1], workflow="partial_observability", budget=TINY,
        matrix={"problem": ["events/two_body_collision"], "observation": ["full", "m"],
                "reconstruction": ["none", "gaussian_mixture"]},
        exclude=[{"observation": "full", "reconstruction": "gaussian_mixture"}],
        masks={"m": {"hidden": ["m1", "m2"]}},
        workflow_options={"partial_observability": {"side_information": ["v2"]}}))
    m = run_study(spec, output_dir=tmp_path / "run")
    assert m.status == "completed" and len(m.trials) == 3
    splits = {str(read_json(tmp_path / "run" / t["path"] / "details.json")["split"])
              for t in m.trials}
    assert len(splits) == 1
    arms = {(t["cond_observation"], t["cond_reconstruction"]) for t in m.trials}
    assert arms == {("full", "none"), ("m", "none"), ("m", "gaussian_mixture")}


def test_distillation_teacher_axis_with_optional_unavailable(tmp_path, monkeypatch):
    from srdiscovery.distillation import teachers

    monkeypatch.setattr(teachers, "teacher_available",
                        lambda n: (False, "xgboost missing") if n == "xgboost" else (True, None))
    spec = load_study(write_study(
        tmp_path / "s.yaml", seeds=[1, 2], workflow="output_distillation", budget=TINY,
        matrix={"problem": ["algebraic/friedman1"], "teacher": ["knn", "poly_ridge", "xgboost"]},
        optional={"teacher": ["xgboost"]}))
    m = run_study(spec, output_dir=tmp_path / "run")
    st = sorted({(t["cond_teacher"], t["status"]) for t in m.trials})
    assert st == [("knn", "completed"), ("poly_ridge", "completed"), ("xgboost", "unavailable")]
    rows = read_parquet(tmp_path / "run/metrics.parquet")
    res = compare_arms(rows, axis="teacher", a="knn", b="poly_ridge", metric="rmse",
                       scope="observed_label", target="y")
    assert res["n_pairs"] == 2


