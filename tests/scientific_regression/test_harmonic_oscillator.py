"""Simple harmonic oscillator: grouped trajectory splits, RHS recovery,
derivative fit reported separately from held-out rollout accuracy."""

import json
import subprocess
import sys

import numpy as np
import pytest

import srdiscovery
from srdiscovery.dynamics import CoefficientCalibrator
from srdiscovery.expressions import EquationSystem
from srdiscovery.systems import load_problem


@pytest.fixture(scope="module")
def sho_fit():
    p = load_problem("ode/simple_harmonic_oscillator")
    gen = p.generate(seed=11, noise=0.01)
    res = srdiscovery.fit_dynamics(
        gen.observations, seed=11, budget={"max_generations": 12, "population_size": 100},
        grammar=p.grammar, solver=p.solver, reference=gen.reference,
        reference_source=gen.reference_source)
    return gen, res


def test_recovers_rhs_and_exports_system(sho_fit, tmp_path):
    gen, res = sho_fit
    sys_ = res.best_equation
    assert isinstance(sys_, EquationSystem) and sys_.states == ("x", "v")
    rec = {m["target"]: m["value"] for m in res.metrics if m["metric"] == "structure_recovered"}
    assert rec == {"x": 1.0, "v": 1.0}
    res.save(tmp_path / "sho")
    d = json.loads((tmp_path / "sho/selected_equation.json").read_text())
    assert d["kind"] == "equation_system" and set(d["equations"]) == {"x", "v"}
    assert "\\frac{d v}{dt}" in d["latex"]
    loaded = srdiscovery.load_fit(tmp_path / "sho")
    y = np.array([0.3, -0.2])
    np.testing.assert_array_equal(loaded.best_equation.rhs(0, y), sys_.rhs(0, y))


def test_grouped_split_and_separate_evidence(sho_fit):
    gen, res = sho_fit
    sp = res.split
    assert sp.unit == "group"
    assert not set(sp.ids("train")) & set(sp.ids("test"))
    scopes = {(m["scope"], m["split"]) for m in res.metrics}
    assert ("derivative_label", "test") in scopes and ("rollout", "test") in scopes
    der = [m for m in res.metrics if m["scope"] == "derivative_label" and m["split"] == "test"]
    assert all(m["reference_source"].startswith("finite_difference") for m in der)
    roll = {m["metric"]: m for m in res.metrics if m["scope"] == "rollout" and m["split"] == "test"}
    assert roll["rollout_failures"]["value"] == 0
    assert roll["rollout_nmse"]["grouping_unit"] == "trajectory"
    assert roll["rollout_nmse"]["value"] < 0.01
    per = res.result.details["rollout"]["test"]
    assert {r["trajectory_id"] for r in per} == set(sp.ids("test"))


def test_rollout_failures_are_reported():
    from srdiscovery.evaluation import rollout_metrics
    from srdiscovery.expressions import EquationModel, parse

    gen = load_problem("ode/simple_harmonic_oscillator").generate(seed=1)
    bad = EquationSystem(("x", "v"), {
        "x": EquationModel(parse("x * x * 10"), "x", ("x", "v"), model_form="ode_rhs"),
        "v": EquationModel(parse("v"), "v", ("x", "v"), model_form="ode_rhs")})
    trajs = list(gen.observations.trajectories())[:4]
    recs, per = rollout_metrics(bad, trajs, split="test")
    m = {r.metric: r for r in recs}
    assert m["rollout_failures"].value >= 1
    assert any(p["status"] != "ok" and p["reason"] for p in per)


def test_rollout_calibration_reduces_training_cost(sho_fit):
    gen, res = sho_fit
    trajs = [t for t in gen.observations.trajectories() if t.group_id in res.split.ids("train")][:3]
    cal = CoefficientCalibrator(n_starts=2, max_nfev=20).fit(res.best_equation, trajs, seed=0)
    assert cal.status in ("improved", "unchanged")
    assert cal.final_cost <= cal.initial_cost
    assert set(cal.parameter_spread)


@pytest.mark.slow
def test_cli_fit_dynamics(tmp_path, repo):
    out = tmp_path / "sho"
    r = subprocess.run([sys.executable, "-m", "srdiscovery", "fit-dynamics",
                        str(repo / "examples/data/sho.csv"), "--states", "x,v", "--time", "t",
                        "--group-column", "group_id", "--seed", "11", "--generations", "12",
                        "--population", "100", "--operators", "add,sub,mul", "--max-depth", "3",
                        "--output", str(out), "--reference", '{"x": "v", "v": "-4*x"}'],
                       capture_output=True, text=True, check=True)
    assert "selected system" in r.stdout
    assert "rollout_nmse" in r.stdout and "structure_recovered = 1" in r.stdout
    assert (out / "report/report.md").read_text().count("Held-out rollouts") == 1
