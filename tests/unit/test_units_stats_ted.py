import numpy as np
import pytest
from scipy import stats

from srdiscovery.evaluation.statistics import (
    compare_arms,
    grouped_bootstrap_ci,
    paired_t_test,
    wilcoxon_signed_rank,
)
from srdiscovery.evaluation.tree_distance import canonical_ted, literal_ted
from srdiscovery.expressions import parse
from srdiscovery.knowledge.units import UnitError, infer_units, parse_units

U = {"k": "N/m", "x": "m", "mass": "kg", "force": "N", "t": "s"}


def test_unit_parsing():
    assert parse_units("N/m") == parse_units("kg/s^2")
    assert parse_units("kg*m/s^2") == parse_units("N")
    assert parse_units("1").dimensionless and parse_units("unknown").free
    with pytest.raises(UnitError):
        parse_units("furlong")


def test_unit_inference():
    ok = infer_units(parse("-(k*x)"), U, target="force")
    assert ok.consistent and ok.matches_target and str(ok.dim) == "m*kg*s^-2"
    bad = infer_units(parse("k + x"), U)
    assert not bad.consistent and "add" in bad.violations[0]
    assert not infer_units(parse("sin(k)"), U).consistent
    assert infer_units(parse("sin(x / x)"), U).consistent
    # free constants absorb units multiplicatively but not additively
    assert infer_units(parse("2.5 * k * x * mass"), U, target="force").consistent
    assert not infer_units(parse("k * x + mass"), U).consistent
    strict = infer_units(parse("2.5 * k * x"), U, constant_policy="dimensionless", target="force")
    assert strict.consistent


def test_paired_t_matches_scipy():
    a = np.array([1.2, 2.3, 3.1, 4.8, 5.0, 6.2])
    b = np.array([1.0, 2.0, 3.5, 4.0, 4.1, 6.0])
    r = paired_t_test(a, b)
    ref = stats.ttest_rel(a, b)
    assert r.statistic == pytest.approx(ref.statistic) and r.p_value == pytest.approx(ref.pvalue)
    assert r.ci_low < r.mean_difference < r.ci_high
    w = wilcoxon_signed_rank(a, b)
    refw = stats.wilcoxon(a, b)
    assert w.p_value == pytest.approx(refw.pvalue)


def test_paired_tests_handle_degenerate_inputs():
    assert paired_t_test([1.0], [2.0]).unavailable_reason
    assert paired_t_test([1, 2, 3], [0, 1, 2]).unavailable_reason == "zero variance of differences"
    assert wilcoxon_signed_rank([1, 2], [1, 2]).unavailable_reason
    r = paired_t_test([1, 2, np.nan, 4], [0, 1, 3, 2.5])
    assert r.n_pairs == 3 and r.details["dropped_nonfinite"] == 1


def test_grouped_bootstrap_is_reproducible_and_grouped():
    v = np.r_[np.zeros(50), np.ones(50)]
    g = np.r_[np.repeat(["a"], 50), np.repeat(["b"], 50)]
    a = grouped_bootstrap_ci(v, g, seed=3, n_resamples=500)
    b = grouped_bootstrap_ci(v, g, seed=3, n_resamples=500)
    assert a == b and a["n_groups"] == 2
    # resampling 2 groups gives only 0, 0.5 or 1 as means
    assert a["low"] == 0.0 and a["high"] == 1.0


def test_compare_arms_pairs_by_condition():
    rows = []
    for seed in (1, 2, 3, 4):
        for arm, val in (("x", seed * 1.0), ("y", seed * 1.0 + 0.5 + 0.01 * seed)):
            rows.append({"metric": "nmse", "split": "test", "scope": "observed_label",
                         "target": "f", "cond_engine": arm, "cond_problem": "p", "seed": seed,
                         "value": val})
    res = compare_arms(rows, axis="engine", a="y", b="x", metric="nmse", scope="observed_label")
    assert res["n_pairs"] == 4 and res["mean_difference"] == pytest.approx(0.525)


def test_tree_edit_distance():
    assert literal_ted(parse("k*x"), parse("k*x")) == 0
    assert literal_ted(parse("a+b"), parse("a*b")) == 1
    assert literal_ted(parse("a"), parse("a + b*c")) == 4
    assert literal_ted(parse("-1.0*(k*x)"), parse("-(k*x)")) == 2
    assert canonical_ted(parse("(x - x) + k"), parse("k")) == 0
    assert literal_ted(parse("2*x"), parse("3*x")) == 0  # constants share one label
