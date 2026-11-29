import json

import numpy as np
import pytest

from srdiscovery.expressions import (
    Call,
    Const,
    EquationModel,
    EquationSystem,
    ExpressionSyntaxError,
    Grammar,
    Var,
    canonical_equal,
    evaluate,
    from_dict,
    literal_equal,
    load_model,
    numeric_equivalence,
    parse,
    simplify,
)
from srdiscovery.expressions.export import (
    compile_python_source,
    sympy_callable,
    to_latex,
    to_python_source,
    to_sympy,
)
from srdiscovery.expressions.operators import PROTECT_EPS, get_operator

X = {"x": np.linspace(-2, 2, 41), "k": np.linspace(1, 5, 41)}


@pytest.mark.parametrize("text", ["-(k * x)", "pdiv(x, k) + sin(x) * 2.5", "plog(x) - psqrt(k)",
                                  "x ** 2 + cube(k)", "exp(x) / k"])
def test_parse_json_roundtrip(text):
    e = parse(text)
    e2 = from_dict(json.loads(json.dumps(e.to_dict())))
    assert literal_equal(e, e2)
    assert literal_equal(parse(str(e)), e)  # infix printing re-parses identically
    np.testing.assert_array_equal(evaluate(e, X), evaluate(e2, X))


@pytest.mark.parametrize("bad", ["__import__('os')", "x.real", "lambda: 1", "x ** 4", "open(x)",
                                 "[x]", "x if k else 1", "sin(x, k)"])
def test_parser_whitelist(bad):
    with pytest.raises(ExpressionSyntaxError):
        parse(bad)


def test_parser_restricts_variables():
    with pytest.raises(ExpressionSyntaxError):
        parse("x + y", variables=["x"])


def test_protected_operator_semantics():
    z = np.array([0.0, 1e-12, 2.0, -4.0])
    np.testing.assert_array_equal(get_operator("pdiv").fn(np.ones(4), z), [1.0, 1.0, 0.5, -0.25])
    np.testing.assert_allclose(get_operator("plog").fn(z), [0.0, 0.0, np.log(2), np.log(4)])
    np.testing.assert_allclose(get_operator("psqrt").fn(z), np.sqrt(np.abs(z)))
    assert np.isfinite(get_operator("pexp").fn(np.array([1e6]))).all()
    assert PROTECT_EPS > 0


def test_div_and_pdiv_are_distinct():
    a, b = parse("x / k"), parse("pdiv(x, k)")
    assert not literal_equal(a, b)
    assert not canonical_equal(a, b)  # protected division stays an opaque function
    # with a zero denominator ordinary division is invalid while pdiv returns 1
    zero = {"x": np.array([1.0, 2.0]), "k": np.array([0.0, 1.0])}
    assert not np.isfinite(evaluate(a, zero)[0])
    assert evaluate(b, zero)[0] == 1.0


def test_complexity_is_stable_and_weighted():
    e = parse("sin(x) + k")
    assert e.complexity() == 1 + 2 + 1 + 1  # add=1, sin=2, two leaves
    g = Grammar(complexity_overrides={"sin": 5.0})
    assert e.complexity(g) == 1 + 5 + 1 + 1


def test_numeric_equivalence_and_vacuous():
    assert numeric_equivalence(parse("k*x"), parse("x*k"), X).equivalent
    assert numeric_equivalence(parse("k*x"), parse("x*k + 1"), X).status == "different"
    neg = {"x": -np.ones(5)}
    res = numeric_equivalence(parse("log(x)"), parse("log(x)"), neg)
    assert res.status == "vacuous" and not res.equivalent


def test_canonical_vs_literal():
    a, b = parse("x*k + k*x"), parse("2*(k*x)")
    assert not literal_equal(a, b)
    assert canonical_equal(a, b)


def test_simplify_preserves_validity():
    # x/x is invalid at x=0, so (x/x)*0 must NOT fold to 0
    e = parse("0 * (x / x)")
    assert simplify(e).key() == e.key()
    assert literal_equal(simplify(parse("0 * (x + k)")), Const(0.0))
    assert literal_equal(simplify(parse("(x - x) + k")), parse("k"))


def test_exports_preserve_semantics():
    e = parse("pdiv(x, k - 3) + plog(x) * 1.5 - psqrt(k)")
    native = evaluate(e, X)
    py = compile_python_source(to_python_source(e))(X)
    sym = sympy_callable(to_sympy(e), ["x", "k"])(X)
    np.testing.assert_allclose(py, native, rtol=0, atol=0)
    np.testing.assert_allclose(sym, native, rtol=1e-12, atol=1e-12)
    assert "pdiv" in to_latex(e)


def test_equation_model_roundtrip_and_bindings():
    m = EquationModel(parse("-1.5 * (k * x)"), "force", ("k", "x"), units={"force": "N"})
    assert list(m.parameters) == ["c0"]
    m2 = load_model(json.loads(m.to_json()))
    arr = np.column_stack([X["k"], X["x"]])
    np.testing.assert_array_equal(m.evaluate(arr), m2.evaluate(X))
    with pytest.raises(ValueError):
        EquationModel(parse("y * x"), "f", ("x",))
    m3 = m.with_parameters({"c0": -2.0})
    assert m3.parameters == {"c0": -2.0}


def test_equation_system_roundtrip():
    sys_ = EquationSystem(("x", "v"), {
        "x": EquationModel(Var("v"), "x", ("x", "v"), model_form="ode_rhs"),
        "v": EquationModel(Call("mul", (Const(-4.0), Var("x"))), "v", ("x", "v"),
                           model_form="ode_rhs"),
    })
    s2 = load_model(json.loads(json.dumps(sys_.to_dict())))
    assert isinstance(s2, EquationSystem)
    np.testing.assert_allclose(s2.rhs(0.0, np.array([1.0, 2.0])), [2.0, -4.0])
    assert "\\frac{d v}{dt}" in sys_.to_latex()
    with pytest.raises(ValueError):
        EquationSystem(("x",), {"x": EquationModel(Var("q"), "x", ("q",), model_form="ode_rhs")})
