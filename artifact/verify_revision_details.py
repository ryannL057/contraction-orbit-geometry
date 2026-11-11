"""Exact checks of numerical details printed in the article.

Complements verify_theory.py; does not claim to verify all analytic arguments.
Requires Python and SymPy only. No numerical search or floating-point decisions.
"""
import json
from fractions import Fraction as R
from pathlib import Path
import sympy as sp

from test_phase_boundary import ThirdStepLadder, FourthStepLadder
from test_all_future_math import determinant
from test_angular_math import solve

HERE = Path(__file__).resolve().parent


def main():
    rows = json.loads((HERE / "artifacts/revision_certificate_details.json").read_text())
    assert len(rows) == 7
    table = (HERE / "app_curve.tex").read_text()
    for row in rows:
        cls = ThirdStepLadder if row["step"] == 3 else FourthStepLadder
        source = next(x for x in cls.rows if str(x[0]) == row["q_lo"])
        lo, hi, c, nums, den = source
        assert str(hi) == row["q_hat"] and str(c) == row["c_star"]
        assert list(map(str, (R(x, den) for x in nums))) == row["weights"]
        r, f, h = cls._blocks(hi, nums, den)
        minors = [determinant([x[:i] for x in h[:i]]) for i in range(1, cls.horizon + 1)]
        assert list(map(str, minors)) == row["minors"]
        for exact, bound in zip(minors, row["printed_lower_bounds"]):
            assert 0 < R(bound) < exact
            k = 0
            while exact * 10**k < 100:
                k += 1
            n = (exact * 10**k).__floor__()
            if R(n, 10**k) == exact:
                n -= 1
            assert R(n, 10**k) == R(bound)
            assert rf"\frac{{{n}}}{{10^{{{k}}}}}" in table
        slope = sum(a*b for a, b in zip(f, solve(h, cls._g())))
        assert slope < 0 and str(slope) == row["f_Hinv_g"]
        assert rf"\frac{{{slope.numerator}}}{{{slope.denominator}}}" in table
        value = (sum(a*b for a, b in zip(f, solve(h, f))) - r
                 + sum(a*b for a, b in zip(cls._g(), solve(h, cls._g())))
                 + 2*c*slope)
        assert value < lo and str(value) == row["support_upper"]
    print("PASS: all seven printed minor bounds and exact angular coefficients.")

    q = sp.symbols("q", real=True)
    P = 108*q**6 - 99*q**4 + 108*q**3 - 106*q**2 + 28*q - 3
    assert P.subs(q, sp.Rational(853, 1000)) == -sp.Rational(5503934595906717, 250000000000000000)
    assert P.subs(q, sp.Rational(2133, 2500)) == sp.Rational(241737428557696263, 61035156250000000000)
    assert sp.expand(4*(9*q*q-2)**3 - (54*q-27*q*q-7)**2 - 27*P) == 0
    print("PASS: exact bracket values and the squaring identity.")

    t = sp.symbols("t", real=True)
    q0 = sp.Rational(2, 5)
    real = imag = 0
    for j in range(1, 4):
        z = sp.expand((1+sp.I*t)**(2*j))
        w = q0**j * (1+t*t)**(3-j)
        real += w*sp.re(z)
        imag += w*sp.im(z)
    A = 3*(11*t**6+285*t**4-135*t**2+359)/125
    B = 4*t*(17*t**4+10*t**2+57)/125
    assert sp.expand(A - (3*(1+t*t)**3 + 9*real)) == 0
    assert sp.expand(B - imag) == 0
    N = 1089*t**12-31426*t**10+600935*t**8-1241020*t**6+1659135*t**4-1860066*t**2+1159929
    assert sp.expand(N-15625*(A*A-19*B*B)) == 0
    assert sp.Poly(N, t).count_roots(0, sp.oo) == 0
    assert A.subs(t, 0) == sp.Rational(1077, 125) and B.subs(t, 0) == 0
    assert -sp.Rational(9, 10)*sum((-q0)**j for j in range(1, 4)) == sp.Rational(171, 625)
    print("PASS: printed Example 1 polynomial, zero nonnegative roots, and omitted endpoint.")

    q0 = sp.Rational(25, 28)
    M = sp.Matrix([[-sp.Rational(1, 4), -sp.Rational(6, 7)],
                   [sp.Rational(6, 7), -sp.Rational(1, 4)]])
    xi = sp.Matrix([1, 0])
    assert M.T*M == q0*q0*sp.eye(2)
    x2 = M*(M*xi+xi)
    assert x2[0]+sp.Rational(9, 10) == -sp.Rational(87, 3920)
    assert sp.Rational(9, 10)-q0 == sp.Rational(1, 140)
    assert sp.Rational(9, 10)+(q0*q0-q0)/(1-q0*q0) == sp.Rational(227, 530)
    assert sp.Rational(9, 10)-sp.Rational(17, 20) == sp.Rational(1, 20)
    assert sp.Rational(17, 20)/(1-sp.Rational(17, 20)) == sp.Rational(17, 3)
    print("PASS: negative and positive motivation examples in the Introduction and Section 6.")

    q0 = sp.Rational(17, 20)
    expected = (sp.Rational(41897569, 35520000),
                sp.Rational(14079757441, 14208000000))
    for k, value in zip((2, 3), expected):
        assert q0**(k+1) > 1-q0
        assert sp.Rational(1, 2) + q0**(2*k+2)/(2*(1-q0*q0)) == value
        assert value > sp.Rational(9, 10)
    assert q0*q0 + sp.Rational(1, 8) == sp.Rational(339, 400)
    assert sp.Rational(339, 400) < sp.Rational(9, 10)
    print("PASS: same-information classical endpoint/contraction comparison at q=17/20.")


if __name__ == "__main__":
    main()
