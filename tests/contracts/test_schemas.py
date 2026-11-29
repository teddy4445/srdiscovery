import json

import pytest
import yaml

jsonschema = pytest.importorskip("jsonschema")


def schema(repo, name):
    return json.loads((repo / "schemas" / name).read_text())


def test_core_smoke_matches_study_schema(repo):
    spec = yaml.safe_load((repo / "examples/studies/core_smoke.yaml").read_text())
    jsonschema.validate(spec, schema(repo, "study.schema.json"))


def test_problem_definitions_match_schema(repo):
    files = sorted((repo / "src/srdiscovery/systems/problems").rglob("*.yaml"))
    assert len(files) >= 2
    for f in files:
        jsonschema.validate(yaml.safe_load(f.read_text()), schema(repo, "problem.schema.json"))


def test_equation_model_schema(repo):
    from srdiscovery.expressions import EquationModel, parse

    m = EquationModel(parse("-1.2 * (k * x)"), "force", ("k", "x"))
    jsonschema.validate(m.to_dict(), schema(repo, "equation_model.schema.json"))
