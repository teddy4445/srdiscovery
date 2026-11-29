"""Every paper has a recipe directory, an inventory entry and an explicit status.

Until a workflow lands, ``reproduce`` must report it as unavailable (exit 3)
with the missing components - never run a stub.
"""

import json

import pytest
from srbench.reproduce import component_state, load_recipe, reproduce

PAPERS = ["scimed", "llm_guided_sr", "graph_spatiotemporal_sr", "ried",
          "physics_diffusion_enrichment", "particle_interface_closure", "boosting_distillation",
          "hidden_layer_distillation"]
FILES = ["README.md", "study.yaml", "smoke.yaml", "data_manifest.yaml", "environment.lock",
         "reports"]


@pytest.mark.parametrize("paper", PAPERS)
def test_recipe_directory_complete(repo, paper):
    d = repo / "benchmarks" / "papers" / paper
    for f in FILES:
        assert (d / f).exists(), f"{paper}/{f}"
    for prof in ("smoke", "paper"):
        r = load_recipe(d, prof)
        assert r["recipe_id"] == paper and r["status"] in ("specified", "smoke-tested")
        if r["status"] == "smoke-tested":
            assert r.get("study"), f"{paper}: smoke-tested recipes must declare a study"


def test_inventory_and_status_cover_all_papers(repo):
    inv = (repo / "benchmarks/docs/paper_inventory.md").read_text()
    status = (repo / "benchmarks/docs/status.md").read_text()
    for p in PAPERS:
        assert f"`{p}`" in inv and f"`{p}`" in status


@pytest.mark.parametrize("paper", PAPERS)
def test_reproduce_reports_unavailable_components(repo, tmp_path, paper):
    rc = reproduce(repo / "benchmarks" / "papers" / paper, profile="smoke", output=tmp_path)
    rec = json.loads((tmp_path / "reproduction_status.json").read_text())
    missing = [c for c in rec["required_components"]
               if component_state(c)[0] == "not_implemented"]
    assert rec["missing_components"] == missing
    if missing:
        assert rc == 3 and rec["status"] == "unavailable" and rec["missing_components"] == missing
    elif not rec.get("missing_optional_dependencies"):
        assert rc == 0 and rec["status"] == "completed", rec
        assert (tmp_path / "run" / "report" / "report.md").is_file()
