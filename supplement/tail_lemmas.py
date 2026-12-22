"""Directional tail lemmas along the threshold curve.

For a compatible orbit the fixed point w lies in the classical endpoint ball
B(alpha0 xi, beta0) with alpha0 = q^2/(1-q^2) and beta0 = q/(1-q^2), and
||F^k(0) - w|| <= q^k ||w||. Young's inequality with a parameter lambda > 0
then gives, exactly as in `eq:angular-tail`,

    -<a, F^k(0)> <= T_k(q, c, lambda)
                 := -alpha0 c + lambda (alpha0^2 + beta0^2)
                    + beta0 sqrt(1 - 4 lambda alpha0 c + 4 lambda^2 alpha0^2)
                    + q^{2k}/(4 lambda).

T_k is strictly decreasing in c and in k, so it suffices to verify
T_k(q, c_dagger(q), lambda) < q at the smallest admissible angle and the
smallest horizon of each range. That is a one-variable inequality over
Q(q)[R] with R = sqrt(12 q^2 + 1); this module reduces it to polynomial sign
conditions and isolates the real roots exactly.

Reduction. Write T_k(q, c, lambda) < q as beta0 sqrt(...) < E with
E := q + c alpha0 - lambda (alpha0^2 + beta0^2) - q^{2k}/(4 lambda). Both
E > 0 and beta0^2 (...) - E^2 < 0 are of the form (A + B R)/norm. Since
R > 0, the sign test

    A < 0  and  A^2 - B^2 (12 q^2 + 1) > 0   ==>   A + B R < 0

(and its mirror for a positive value) needs no case split on the sign of B.
Each resulting polynomial is checked to have no real root in the closed
interval, so its sign is decided by one interior evaluation.
"""

import sympy as sp

q, R = sp.symbols('q R', positive=True)
MIN = 12 * q ** 2 + 1

# (horizon, lambda, q_lo, q_hi). The ranges tile [1/2, 1067/1250]; the first
# two are what the curve theorem uses, the third supports the near-aligned
# extension of the fourth-step ladder.
CASES = (
    (3, sp.Rational(1, 4), sp.Rational(1, 2), sp.Rational(31, 40)),
    (4, sp.Rational(1, 5), sp.Rational(31, 40), sp.Rational(83, 100)),
    (5, sp.Rational(3, 20), sp.Rational(83, 100), sp.Rational(1067, 1250)),
)


def reduce_field(expr):
    """expr in Q(q)[R] -> (A, B) with expr == A + B R modulo R^2 = MIN."""
    poly = sp.Poly(sp.expand(expr), R)
    even = odd = sp.Integer(0)
    for (degree,), coeff in poly.terms():
        power = MIN ** (degree // 2)
        if degree % 2:
            odd += coeff * power
        else:
            even += coeff * power
    return sp.expand(sp.simplify(even)), sp.expand(sp.simplify(odd))


def divide_field(numerator, denominator):
    """(A+BR)/(C+DR) -> (A', B', norm) with norm a polynomial in q alone."""
    a, b = reduce_field(numerator)
    c, d = reduce_field(denominator)
    norm = sp.expand(sp.simplify(c ** 2 - d ** 2 * MIN))
    a2, b2 = reduce_field(sp.expand((a + b * R) * (c - d * R)))
    return a2, b2, norm


def _curve_angle():
    t = (R - 1) / 9 - 2 * q ** 2 / 3
    width = 2 * q ** 2 + 3 * t + 1          # = sqrt(4q^2 + 4t + 1) on the curve
    a, b, norm = divide_field(2 * q ** 2 - 4 * t ** 2 - t, q * width)
    return (a + b * R) / norm


def sign_data(horizon, lam):
    """Return the polynomials whose signs prove T_horizon < q on the curve."""
    angle = _curve_angle()
    alpha0 = q ** 2 / (1 - q ** 2)
    beta0 = q / (1 - q ** 2)
    radicand = 1 - 4 * lam * alpha0 * angle + 4 * lam ** 2 * alpha0 ** 2
    excess = (q + angle * alpha0 - lam * (alpha0 ** 2 + beta0 ** 2)
              - q ** (2 * horizon) / (4 * lam))

    num, den = sp.fraction(sp.cancel(sp.together(
        sp.expand(beta0 ** 2 * radicand - excess ** 2))))
    a, b, norm = divide_field(num, den)
    enum, eden = sp.fraction(sp.cancel(sp.together(sp.expand(excess))))
    ea, eb, enorm = divide_field(enum, eden)
    return {
        "A": sp.Poly(sp.expand(a), q),
        "P": sp.Poly(sp.expand(sp.expand(a) ** 2 - sp.expand(b) ** 2 * MIN), q),
        "norm": sp.Poly(sp.expand(norm), q),
        "A_E": sp.Poly(sp.expand(ea), q),
        "P_E": sp.Poly(sp.expand(sp.expand(ea) ** 2 - sp.expand(eb) ** 2 * MIN), q),
        "norm_E": sp.Poly(sp.expand(enorm), q),
    }


WANTED = {"A": -1, "P": 1, "norm": 1, "A_E": 1, "P_E": 1, "norm_E": 1}


def verify(horizon, lam, low, high):
    """Check every sign condition on the closed interval [low, high]."""
    data = sign_data(horizon, lam)
    middle = (low + high) / 2
    report = {}
    for name, polynomial in data.items():
        # count_roots is an exact Sturm count on the closed interval; the
        # previous filter compared isolated roots against a 30-digit numeric
        # evaluation, which is the one place this module left exact arithmetic.
        interior = polynomial.count_roots(low, high)
        value = polynomial.eval(middle)
        report[name] = {
            "degree": polynomial.degree(),
            "roots_in_range": interior,
            "sign_at_midpoint": int(sp.sign(value)),
            "holds": interior == 0 and int(sp.sign(value)) == WANTED[name],
        }
    return report


ALIGNED_SEXTIC = (108 * q ** 6 - 99 * q ** 4 + 108 * q ** 3
                  - 106 * q ** 2 + 28 * q - 3)


def third_step_curve():
    """P_3 from b_3 = q, and its specialization to the aligned direction.

    Setting b_3(q, c_3(t)) = q in `eq:angular-three-param` and squaring gives
    P_3. At c = 1 the parameter is t_0 = (sqrt(9q^2-2) - 1)/6; writing the
    substituted polynomial as A + B sqrt(9q^2-2) and rationalizing, the
    result must be divisible by the sextic of `thm:all-future-backward`,
    whose root in (0.853, 0.8532) is q_dagger.
    """
    t = sp.symbols('t', positive=True)
    Q = q ** 2
    radicand = 9 * Q ** 2 + 12 * Q * t - 2 * Q + 12 * t ** 2 + 4 * t + 1
    inner = 3 * Q ** 2 + 5 * Q * t - 2 * Q + 8 * t ** 2 + 3 * t + 1
    p3 = sp.expand(inner ** 2 - radicand)

    surd = sp.symbols('s', positive=True)                 # s = sqrt(9Q - 2)
    substituted = sp.Poly(sp.expand(p3.subs(t, (surd - 1) / 6)), surd)
    even = odd = sp.Integer(0)
    for (degree,), coeff in substituted.terms():
        power = (9 * Q - 2) ** (degree // 2)
        if degree % 2:
            odd += coeff * power
        else:
            even += coeff * power
    rationalized = sp.expand(even ** 2 - odd ** 2 * (9 * Q - 2))
    quotient, remainder = sp.div(sp.Poly(rationalized, q),
                                 sp.Poly(ALIGNED_SEXTIC, q))
    # Count directly on the closed rational interval: numerical evaluation
    # of algebraic roots is unnecessary and cannot certify boundary exclusion.
    roots = quotient.count_roots(sp.Rational(853, 1000),
                                 sp.Rational(8532, 10000))
    return {
        "degree_t": sp.Poly(p3, t).degree(),
        "degree_q": sp.Poly(p3, q).degree(),
        "irreducible": len(sp.factor_list(p3)[1]) == 1,
        "divisible_by_aligned_sextic": remainder.is_zero,
        "cofactor_degree": quotient.degree(),
        "cofactor_roots_near_q_dagger": int(roots),
    }


def main():
    report = third_step_curve()
    good = (report["irreducible"] and report["divisible_by_aligned_sextic"]
            and report["cofactor_roots_near_q_dagger"] == 0)
    print("third-step curve P_3: %s" % ("verified" if good else "FAILED"))
    for name, value in report.items():
        print("    %-32s %s" % (name, value))
    ok = good
    for horizon, lam, low, high in CASES:
        report = verify(horizon, lam, low, high)
        good = all(row["holds"] for row in report.values())
        ok = ok and good
        print("k >= %d, lambda = %s, q in [%s, %s]: %s"
              % (horizon, lam, low, high, "verified" if good else "FAILED"))
        for name, row in report.items():
            print("    %-7s degree %-3d roots in range %d  sign %+d  %s"
                  % (name, row["degree"], row["roots_in_range"],
                     row["sign_at_midpoint"], "ok" if row["holds"] else "BAD"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
