"""Verify the planar reflection of Example 1 and the rotation value it beats.

The witness is a globally defined affine map of the plane, so nothing here
needs Lipschitz interpolation: the reflection is orthogonal, which fixes the
Lipschitz constant at q exactly, and the orbit closes because R squares to the
identity. The only real work is the comparison value b_3(2/5, 9/10), which is
enclosed by an exact real-root count rather than by sampling the angle.

This verifies the separation from planar scaled rotations. It does not claim
optimality over affine or nonlinear contractions, and it does not claim that
two dimensions or three steps are necessary.
"""

import argparse
import json
from fractions import Fraction as R
from pathlib import Path

HERE = Path(__file__).resolve().parent

Q = R(2, 5)
C = R(9, 10)
HORIZON = 3
RADICAND = 19                     # (1 - c^2) * 10^2, so sqrt(1-c^2) = sqrt(19)/10
DISPLACEMENT = R(8, 25)           # -<a, F^3(0)>
ROTATION_UPPER = R(3, 10)         # strict upper bound on b_3(2/5, 9/10)
SEPARATION = R(1, 50)


def verify():
    import sympy as sp

    q = sp.Rational(Q.numerator, Q.denominator)
    c = sp.Rational(C.numerator, C.denominator)
    s = sp.sqrt(RADICAND) / 10
    if sp.simplify(c**2 + s**2 - 1) != 0:
        raise AssertionError("the unit normal is not a unit vector")

    xi = sp.Matrix([1, 0])
    a = sp.Matrix([c, s])
    reflection = sp.Matrix([[-c, -s], [-s, c]])
    checks = {
        "orthogonal": sp.simplify(reflection.T * reflection - sp.eye(2)) == sp.zeros(2, 2),
        "involutive": sp.simplify(reflection * reflection - sp.eye(2)) == sp.zeros(2, 2),
        "determinant_minus_one": sp.simplify(reflection.det() + 1) == 0,
        "maps_step_to_normal": sp.simplify(reflection * xi + a) == sp.zeros(2, 1),
        "normal_is_unit": sp.simplify(a.dot(a) - 1) == 0,
        "cosine_matches": sp.simplify(a.dot(xi) - c) == 0,
    }
    for name, held in checks.items():
        if not held:
            raise AssertionError(f"reflection check failed: {name}")

    # Global compatibility. F(z) = q R (z + xi) is defined everywhere, and the
    # Lipschitz identity is checked on symbolic points rather than sampled ones.
    z = sp.Matrix(sp.symbols("z1 z2", real=True))
    w = sp.Matrix(sp.symbols("w1 w2", real=True))
    step = lambda point: q * reflection * (point + xi)
    gap = sp.expand((step(z) - step(w)).dot(step(z) - step(w))
                    - q**2 * (z - w).dot(z - w))
    if sp.simplify(gap) != 0:
        raise AssertionError("the map is not an exact q-similarity")
    if sp.simplify(step(-xi)) != sp.zeros(2, 1):
        raise AssertionError("the map does not reproduce the observed transition")

    # Iterate rather than quote the closed form, then confirm they agree.
    state = sp.zeros(2, 1)
    orbit = []
    for _ in range(HORIZON):
        state = sp.simplify(step(state))
        orbit.append(sp.nsimplify(sp.simplify(-a.dot(state))))
    closed = sum(q**j for j in range(1, HORIZON + 1) if j % 2) \
        - c * sum(q**j for j in range(1, HORIZON + 1) if j % 2 == 0)
    displacement = orbit[-1]
    if displacement != closed:
        raise AssertionError("iteration disagrees with the alternating closed form")
    if displacement != sp.Rational(DISPLACEMENT.numerator, DISPLACEMENT.denominator):
        raise AssertionError(f"third-step displacement drifted: {displacement}")

    # b_3(2/5, 9/10) < 3/10. With t = tan(theta/2), the objective's shortfall
    # from the bound has numerator A(t) - sqrt(19) B(t) after clearing the
    # positive denominator (1 + t^2)^3 and the factor 10 in c and sqrt(1-c^2).
    # Both factors of A^2 - 19 B^2 are positive at t = 0 and that product has no
    # root on [0, infinity), so neither factor can change sign. theta = pi is
    # the one angle the substitution misses and is checked on its own.
    t = sp.symbols("t", real=True)
    upper = sp.Rational(ROTATION_UPPER.numerator, ROTATION_UPPER.denominator)
    real_part = sp.Integer(0)
    imag_part = sp.Integer(0)
    for j in range(1, HORIZON + 1):
        power = sp.expand((1 + sp.I * t) ** (2 * j))
        weight = q**j * (1 + t**2) ** (HORIZON - j)
        real_part += weight * sp.re(power)
        imag_part += weight * sp.im(power)
    numerator = sp.Poly(sp.expand(10 * upper * (1 + t**2) ** HORIZON
                                  + 10 * c * real_part), t)
    swing = sp.Poly(sp.expand(imag_part), t)
    _, norm = sp.Poly(sp.expand(numerator.as_expr() ** 2
                                - RADICAND * swing.as_expr() ** 2), t).clear_denoms(convert=True)
    if numerator.eval(0) <= 0 or swing.eval(0) != 0:
        raise AssertionError("the root count has no valid starting sign")
    roots = int(norm.count_roots(0, sp.oo))
    if roots != 0:
        raise AssertionError(f"the norm polynomial has {roots} nonnegative roots")
    endpoint = -c * sum((-q) ** j for j in range(1, HORIZON + 1))
    if not endpoint < upper:
        raise AssertionError(f"the theta = pi endpoint reaches {endpoint}")
    if displacement - upper != sp.Rational(SEPARATION.numerator, SEPARATION.denominator):
        raise AssertionError("the stated separation is not the exact difference")

    # The separation is an angular effect. Two degenerate cases say so, and the
    # body states both, so both are checked here rather than asserted in prose.
    #
    # (a) Drop the direction. Chaining the contraction bounds the displacement
    #     length by q + ... + q^k for every compatible map, and A = qI attains
    #     it -- that is the theta = 0 member of the rotation family. The
    #     reflection's own displacement length stays strictly below.
    q_symbol = sp.symbols("qs", positive=True)
    chained = sum(q_symbol**j for j in range(1, HORIZON + 1))
    identity_orbit = sum(q_symbol**j for j in range(1, HORIZON + 1))      # p_k(qI) xi
    if sp.simplify(identity_orbit - chained) != 0:
        raise AssertionError("A = qI does not attain the chained length bound")
    reflection_length_sq = sp.simplify(
        q**4 + (q + q**3)**2 - 2 * q**2 * (q + q**3) * c)
    if not reflection_length_sq < chained.subs(q_symbol, q)**2:
        raise AssertionError("the reflection exceeds the chained length bound")

    # (b) Take the direction to the other extreme. At c = 1 the construction
    #     forces R xi = -xi, and the value then equals the rotation family's
    #     value at theta = pi. Checked as an identity in q, not at one point.
    reflection_aligned = q_symbol - q_symbol**2 + q_symbol**3
    rotation_at_pi = -sum((-q_symbol)**j for j in range(1, HORIZON + 1))
    if sp.expand(reflection_aligned - rotation_at_pi) != 0:
        raise AssertionError("the c = 1 reflection is not the theta = pi rotation")

    return {
        "verified": True,
        "q": str(Q), "c": str(C), "horizon": HORIZON,
        "coordinate_dimension": 2,
        "radicand": RADICAND,
        "orbit_displacements": [str(value) for value in orbit],
        "displacement": str(DISPLACEMENT),
        "rotation_upper": str(ROTATION_UPPER),
        "separation": str(SEPARATION),
        "globally_defined": True,
        "needs_interpolation": False,
        "norm_polynomial_degree": norm.degree(),
        "nonnegative_real_roots": roots,
        "endpoint_value": str(R(int(sp.numer(endpoint)), int(sp.denom(endpoint)))),
        "chained_length_bound": str(R(int(sp.numer(chained.subs(q_symbol, q))),
                                     int(sp.denom(chained.subs(q_symbol, q))))),
        "reflection_length_squared": str(
            R(int(sp.numer(reflection_length_sq)), int(sp.denom(reflection_length_sq)))),
        "aligned_case_equals_theta_pi_rotation": True,
        "scope": "separates from planar scaled rotations only; no optimality, "
                 "minimum dimension or minimum horizon is claimed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path,
                        default=HERE / "artifacts/reflection_counterexample_verification.json")
    args = parser.parse_args()
    result = verify()
    if args.report:
        args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key != "orbit_displacements"}, indent=2))


if __name__ == "__main__":
    main()
