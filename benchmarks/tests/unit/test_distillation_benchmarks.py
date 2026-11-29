"""Distillation benchmark tables and recipes."""


import pytest
import yaml


def test_planner_records_missing_data_as_unavailable(tmp_path, monkeypatch):
    from srdiscovery.experiments.planner import plan_study
    from srdiscovery.experiments.spec import load_study

    monkeypatch.setenv("SRDISCOVERY_DATA_DIR", str(tmp_path / "empty"))
    spec = load_study({"schema_version": 1, "study_id": "d", "seeds": [1],
                       "matrix": {"problem": ["tabular/1027_esl"]}})
    (t,) = plan_study(spec).trials
    assert t.planned_status == "unavailable" and "srdiscovery fetch" in t.reason


def test_manifests_pin_every_reachable_table():
    for rec, n_paper in (("boosting_distillation", 2), ("hidden_layer_distillation", 3)):
        m = yaml.safe_load(open(f"benchmarks/papers/{rec}/data_manifest.yaml"))
        reach = [s for s in m["sources"] if s.get("url")]
        assert all(len(s["sha256"]) == 64 and s["path"].endswith(".tsv.gz") for s in reach)
        assert sum("paper dataset" in s["description"] for s in reach) == n_paper
        assert any(not s.get("url") for s in m["sources"])  # missing inputs stay explicit


@pytest.mark.parametrize("rec,n", [("boosting_distillation", 3), ("hidden_layer_distillation", 3)])
def test_distillation_recipes_plan(rec, n):
    from srbench.reproduce import load_recipe

    from srdiscovery.experiments.planner import plan_study
    from srdiscovery.experiments.spec import load_study

    r = load_recipe(f"benchmarks/papers/{rec}", "reference")
    assert len(r["studies"]) == n
    for st in r["studies"].values():
        assert plan_study(load_study(dict(st), profile="reference")).trials
