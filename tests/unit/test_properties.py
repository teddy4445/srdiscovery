"""Hypothesis property tests: parse/print round trip, simplify validity, export parity."""

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from srdiscovery.expressions import Call, Const, Var, evaluate, from_dict, parse, simplify
from srdiscovery.expressions.export import (
    compile_python_source,
    sympy_callable,
    to_python_source,
    to_sympy,
)

VARS = ("x", "y")
UNARY = ("neg", "sin", "cos", "square", "pexp", "plog", "abs")
BINARY = ("add", "sub", "mul", "pdiv")

consts = st.floats(-5, 5, allow_nan=False, allow_infinity=False).map(
    lambda v: Const(round(v, 3)))
leaves = st.one_of(st.sampled_from(VARS).map(Var), consts)


def _extend(children):
    return st.one_of(
        st.tuples(st.sampled_from(UNARY), children).map(lambda t: Call(t[0], (t[1],))),
        st.tuples(st.sampled_from(BINARY), children, children).map(
            lambda t: Call(t[0], (t[1], t[2]))))


exprs = st.recursive(leaves, _extend, max_leaves=8)
RNG = np.random.default_rng(0)
DATA = {"x": RNG.uniform(-2, 2, 64), "y": RNG.uniform(0.1, 3, 64)}
CFG = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _ev(e):
    with np.errstate(all="ignore"):
        return np.asarray(evaluate(e, DATA), float) * np.ones(64)


def _close(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return np.allclose(a[ok], b[ok], rtol=1e-6, atol=1e-8) and np.array_equal(
        np.isfinite(a), np.isfinite(b))


@CFG
@given(exprs)
def test_print_parse_round_trip_preserves_values(e):
    assert _close(_ev(parse(str(e))), _ev(e))


@CFG
@given(exprs)
def test_dict_round_trip_is_exact(e):
    assert from_dict(e.to_dict()).key() == e.key()


@CFG
@given(exprs)
def test_simplify_preserves_values_where_defined(e):
    a, b = _ev(e), _ev(simplify(e))
    ok = np.isfinite(a) & np.isfinite(b)
    assert np.allclose(a[ok], b[ok], rtol=1e-6, atol=1e-8)
    assert simplify(e).size() <= e.size()


@CFG
@given(exprs)
def test_python_export_parity(e):
    f = compile_python_source(to_python_source(e))
    with np.errstate(all="ignore"):
        got = np.asarray(f(DATA), float) * np.ones(64)
    assert _close(got, _ev(e))


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(exprs)
def test_sympy_export_parity(e):
    f = sympy_callable(to_sympy(e), list(VARS))
    with np.errstate(all="ignore"):
        got = np.asarray(f(DATA), float) * np.ones(64)
    a = _ev(e)
    ok = np.isfinite(a) & np.isfinite(got)
    assert np.allclose(got[ok], a[ok], rtol=1e-6, atol=1e-8)
