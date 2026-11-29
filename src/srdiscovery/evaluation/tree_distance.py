"""Tree edit distance (Zhang–Shasha) on literal and canonical expression trees.

Unit costs for insert, delete and relabel. Labels: operator ID for calls,
variable name for variables, and ``const`` for every constant (so the
distance measures structure, not coefficient values). The canonical variant
first applies the semantics-preserving ``simplify``.
"""

from __future__ import annotations

from ..expressions.ast import Call, Const, Expr, Var
from ..expressions.normalize import simplify


def _label(n: Expr) -> str:
    if isinstance(n, Call):
        return n.op
    if isinstance(n, Var):
        return n.name
    assert isinstance(n, Const)
    return "const"


def _postorder(expr: Expr):
    labels: list = []
    lmd: list = []

    def rec(n: Expr) -> int:
        kids = n.children()
        first = None
        for c in kids:
            i = rec(c)
            if first is None:
                first = lmd[i]
        labels.append(_label(n))
        idx = len(labels) - 1
        lmd.append(idx if first is None else first)
        return idx

    rec(expr)
    return labels, lmd


def tree_edit_distance(a: Expr, b: Expr) -> int:
    la, lma = _postorder(a)
    lb, lmb = _postorder(b)
    na, nb = len(la), len(lb)

    def keyroots(lmd):
        seen, out = set(), []
        for i in range(len(lmd) - 1, -1, -1):
            if lmd[i] not in seen:
                seen.add(lmd[i])
                out.append(i)
        return sorted(out)

    td = [[0] * nb for _ in range(na)]
    for i in keyroots(lma):
        for j in keyroots(lmb):
            li, lj = lma[i], lmb[j]
            m, n = i - li + 2, j - lj + 2
            fd = [[0] * n for _ in range(m)]
            for x in range(1, m):
                fd[x][0] = fd[x - 1][0] + 1
            for y in range(1, n):
                fd[0][y] = fd[0][y - 1] + 1
            for x in range(1, m):
                for y in range(1, n):
                    ix, jy = li + x - 1, lj + y - 1
                    if lma[ix] == li and lmb[jy] == lj:
                        cost = 0 if la[ix] == lb[jy] else 1
                        fd[x][y] = min(fd[x - 1][y] + 1, fd[x][y - 1] + 1, fd[x - 1][y - 1] + cost)
                        td[ix][jy] = fd[x][y]
                    else:
                        px, py = lma[ix] - li, lmb[jy] - lj
                        fd[x][y] = min(fd[x - 1][y] + 1, fd[x][y - 1] + 1, fd[px][py] + td[ix][jy])
    return td[na - 1][nb - 1]


def literal_ted(a: Expr, b: Expr) -> int:
    return tree_edit_distance(a, b)


def canonical_ted(a: Expr, b: Expr) -> int:
    return tree_edit_distance(simplify(a), simplify(b))


# --------------------------------------------------------------------------------------
# Expression tree distance (after Taheri et al., LLM-guided SR, 2026): simultaneous root-to-leaf comparison; identical leaves 0, different variables
# 1, different numbers alpha*|v1 - v2| capped at 1, leaf vs internal node 1, different
# operators 1; for commutative operators the cheaper of the direct and crossed child
# matching; summed and normalised by the number of node comparisons, so the value lies in
# [0, 1] with 0 = structurally identical.

_COMMUTATIVE = {"add", "mul", "max", "min"}


def _etd(a: Expr, b: Expr, alpha: float) -> tuple[float, int]:
    from ..expressions.ast import Call, Const, Var

    if not isinstance(a, Call) and not isinstance(b, Call):
        if isinstance(a, Const) and isinstance(b, Const):
            return min(1.0, alpha * abs(float(a.value) - float(b.value))), 1
        if isinstance(a, Var) and isinstance(b, Var):
            return (0.0 if a.name == b.name else 1.0), 1
        return 1.0, 1
    if not (isinstance(a, Call) and isinstance(b, Call)):
        return 1.0, 1
    if a.op != b.op or len(a.args) != len(b.args):
        return 1.0, 1
    if len(a.args) == 1:
        d, n = _etd(a.args[0], b.args[0], alpha)
        return d, n + 1
    (a1, a2), (b1, b2) = a.args, b.args
    direct = [_etd(a1, b1, alpha), _etd(a2, b2, alpha)]
    best = (direct[0][0] + direct[1][0], direct[0][1] + direct[1][1])
    if a.op in _COMMUTATIVE:
        cross = [_etd(a1, b2, alpha), _etd(a2, b1, alpha)]
        c = (cross[0][0] + cross[1][0], cross[0][1] + cross[1][1])
        best = min(best, c)
    return best[0], best[1] + 1


def expression_tree_distance(a: Expr, b: Expr, *, alpha: float = 0.1) -> float:
    """Normalised expression tree distance in [0, 1] (0 = structurally identical); the
    metric defined in Taheri et al. (LLM-guided SR, Sci. Rep. 2026)."""
    d, n = _etd(a, b, alpha)
    return float(d / n) if n else 0.0
