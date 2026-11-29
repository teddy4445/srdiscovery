"""Scientist review CLI, interactive HTML report, and the new suites."""

import json

import pytest
import yaml

from srdiscovery.cli import main
from srdiscovery.experiments import run_study

HOOKE = {"schema_version": 1, "study_id": "rv", "seeds": [1],
         "matrix": {"problem": ["algebraic/hooke"]},
         "budget": {"max_generations": 4, "population_size": 30}}


@pytest.fixture
def run(tmp_path):
    run_study(HOOKE, output_dir=tmp_path / "r")
    return tmp_path / "r"


def test_review_decide_and_revise(run, tmp_path, capsys):
    tid = json.loads((run / "plan.json").read_text())["trials"][0]["trial_id"]
    assert main(["review", "list", str(run)]) == 0
    assert tid in capsys.readouterr().out
    assert main(["review", "decide", str(run), "--trial", tid, "--reject", "0",
                 "--note", "offset"]) == 0
    assert main(["review", "decide", str(run), "--trial", tid]) == 2  # neither flag
    out = tmp_path / "rev.yaml"
    assert main(["review", "revise", str(run), "--unit", "k=N/m", "--output", str(out)]) == 0
    st = yaml.safe_load(out.read_text())
    assert st["study_id"] == "rv-rev1"
    assert st["revision"]["decisions"][0]["decision"] == "reject"
    assert st["matrix"]["objective"] == ["default", "reviewed_units"]
    assert main(["study", "validate", str(out)]) == 0


def test_html_report_is_self_contained(run):
    from srdiscovery.experiments.report import generate_report

    generate_report(run)
    page = (run / "report" / "report.html").read_text()
    assert page.startswith("<!DOCTYPE html>") and "<script>" in page
    assert "http://" not in page and "https://" not in page
    assert 'id="trials"' in page and "Structure recovery" in page


@pytest.mark.parametrize("suite", ["core_smoke"])
def test_suites_validate(suite):
    assert main(["study", "validate", f"examples/studies/{suite}.yaml"]) == 0


def test_unit_prior_scale_policy_admits_dimensioned_constant():
    from srdiscovery.expressions import parse
    from srdiscovery.knowledge.priors import UnitPriorObjective

    units = {"eps": "1", "A": "m^2", "T": "K", "P": "W"}
    law = parse("5.67e-08 * (eps * A * square(square(T)))")
    dimless = UnitPriorObjective(units, "P", mode="hard", constant_policy="dimensionless")
    scale = UnitPriorObjective(units, "P", mode="hard", constant_policy="scale")
    assert not dimless.check(law).consistent or dimless.check(law).matches_target is False
    assert scale.check(law).consistent
    assert not scale.check(parse("5.67e-08 * (A + T)")).consistent
