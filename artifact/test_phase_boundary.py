"""Exact checks for the second-step curve Q_2(c) and all-future certificates.

The rational checks use standard-library arithmetic. The quadratic-field checks use a
minimal Q[sqrt 2] representation rather than a floating-point square root.
These regressions verify the algebraic identities and rational multiplier
certificates used in Appendix C. The symbolic elimination check uses SymPy
with numerical evaluation disabled; tail_lemmas.py additionally verifies the
polynomial sign conditions on the full closed parameter intervals.
"""

import math
from fractions import Fraction as R
import unittest
from unittest.mock import patch

from phase_boundary import (
    angle_two, conic_residual, curve_point, radical, support_two,
)
from test_all_future_math import add_scaled, interpolation_matrices, zeros
from test_angular_math import solve


MS = ("1/6", "1/7", "3/17", "4/23", "5/28", "1/5", "7/40", "2/11")

# Third-step certificates on 31/40 <= q <= 797/1000, the band left over
# between the k >= 3 tail lemma (which covers q <= 31/40) and the angular cut
# c <= 199/200 of the curve theorem. Rows are as in LADDER below.
THIRD_LADDER = (
    (R(31, 40), R(63, 80), R(3963, 4000),
     (161, 233, 285, 112, 228, 311), 1000),
    (R(63, 80), R(797, 1000), R(49673, 50000),
     (207, 174, 319, 206, 157, 393), 1000),
    (R(797, 1000), R(4, 5), R(199041, 200000),
     (198, 186, 308, 186, 171, 368), 1000),
)

# Extension of the fourth-step ladder of Appendix A.3 past its former top
# cutoff 83/100, up to the aligned endpoint (2 + sqrt2)/4 of the threshold
# curve. Each row is (q_lo, q_hat, c_star, numerators, denominator): on
# q_lo <= q <= q_hat and c >= c_star the certificate gives -<a, x_4> < q_lo.
LADDER = (
    (R(83, 100), R(21, 25), R(99916, 100000),
     (107, 134, 179, 199, 65, 69, 136, 137, 159, 229), 1000),
    (R(21, 25), R(169, 200), R(999724, 1000000),
     (193, 289, 360, 373, 59, 185, 264, 161, 359, 362), 2000),
    (R(169, 200), R(17, 20), R(999890, 1000000),
     (173, 310, 372, 339, 30, 177, 289, 150, 344, 321), 2000),
    (R(17, 20), R(1067, 1250), R(999981, 1000000),
     (205, 98, 108, 277, 153, 112, 44, 186, 153, 352), 1000),
)


class Surd:
    """a + b*sqrt(d) with exact rational a, b and squarefree-enough d > 0."""

    def __init__(self, a, b=0, d=2):
        self.a, self.b, self.d = R(a), R(b), R(d)

    def _lift(self, o):
        return o if isinstance(o, Surd) else Surd(o, 0, self.d)

    def __add__(self, o):
        o = self._lift(o)
        return Surd(self.a + o.a, self.b + o.b, self.d)

    def __sub__(self, o):
        o = self._lift(o)
        return Surd(self.a - o.a, self.b - o.b, self.d)

    def __mul__(self, o):
        o = self._lift(o)
        return Surd(self.a * o.a + self.d * self.b * o.b,
                    self.a * o.b + self.b * o.a, self.d)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = self._lift(o)
        norm = o.a * o.a - self.d * o.b * o.b
        conj = Surd(o.a, -o.b, self.d)
        prod = self * conj
        return Surd(prod.a / norm, prod.b / norm, self.d)

    def is_zero(self):
        return self.a == 0 and self.b == 0

    def at_least(self, rational):
        """Exactly decide  self >= rational,  assuming sqrt(d) > 0."""
        lhs = R(rational) - self.a          # want  lhs <= b*sqrt(d)
        if self.b >= 0:
            return lhs <= 0 or lhs * lhs <= self.b * self.b * self.d
        return lhs <= 0 and lhs * lhs >= self.b * self.b * self.d


def rational_sqrt(d):
    """Exact square root of a positive rational, or None when irrational."""
    d = R(d)
    num, den = _isqrt_exact(d.numerator), _isqrt_exact(d.denominator)
    return None if num is None or den is None else R(num, den)


def _isqrt_exact(n):
    """Exact integer square root, or None when n is not a perfect square.

    math.isqrt is exact for every nonnegative int; the previous float probe
    could miss a perfect square above 2**53 and overflow beyond that.
    """
    if n < 0:
        return None
    root = math.isqrt(n)
    return root if root * root == n else None


def exact_angle(q):
    """c_dagger(q) as an element of Q[sqrt(12 q^2 + 1)].

    When that radicand happens to be a rational square the quadratic field
    degenerates, so the value is returned with a zero irrational part.
    """
    d = 12 * q * q + 1
    exact = rational_sqrt(d)
    if exact is not None:
        t = (exact - 1) / 9 - R(2, 3) * q * q
        numer = 2 * q * q - 4 * t * t - t
        return Surd(numer / (q * (2 * q * q + 3 * t + 1)), 0, d)
    root = Surd(0, 1, d)                                  # sqrt(12 q^2 + 1)
    t = (root - 1) * R(1, 9) - Surd(R(2, 3) * q * q, 0, d)
    two_q2 = Surd(2 * q * q, 0, d)
    numer = two_q2 - R(4) * t * t - t
    denom = Surd(q, 0, d) * (two_q2 + R(3) * t + Surd(1, 0, d))
    return numer / denom


class ThresholdCurve(unittest.TestCase):

    def test_parameterization_solves_the_conic(self):
        for m in MS:
            q, t, _ = curve_point(R(m))
            self.assertEqual(conic_residual(q, t), 0, m)

    def test_radical_is_rational_on_the_curve(self):
        for m in MS:
            q, t, _ = curve_point(R(m))
            self.assertEqual(radical(q, t) ** 2, 4 * q * q + 4 * t + 1, m)
            self.assertGreater(radical(q, t), 0, m)

    def test_second_step_support_equals_q(self):
        for m in MS:
            q, t, _ = curve_point(R(m))
            self.assertEqual(support_two(q, t), q, m)

    def test_angle_matches_the_parameterization(self):
        for m in MS:
            q, t, c = curve_point(R(m))
            self.assertEqual(angle_two(q, t), c, m)
            self.assertLessEqual(c, 1)
            self.assertGreater(c, 0)

    def test_admissible_parameter_range(self):
        # eq:angular-two-param requires -1/4 <= t <= q.
        for m in MS:
            q, t, _ = curve_point(R(m))
            self.assertGreaterEqual(t, R(-1, 4), m)
            self.assertLessEqual(t, q, m)

    def test_half_integer_edge_is_exactly_22_over_27(self):
        q, t, c = curve_point(R(1, 6))
        self.assertEqual(q, R(1, 2))
        self.assertEqual(t, R(-1, 18))
        self.assertEqual(c, R(22, 27))

    def test_monotone_in_the_parameter(self):
        pts = [curve_point(R(m)) for m in
               ("1/12", "1/9", "1/7", "1/6", "2/11", "3/16", "1/5")]
        qs = [p[0] for p in pts]
        cs = [p[2] for p in pts]
        self.assertEqual(qs, sorted(qs))
        self.assertEqual(cs, sorted(cs))

    def test_aligned_endpoint_is_two_plus_root_two_over_four(self):
        # t = -1/4 forces 4 Q^2 - 3 Q + 1/16 = 0 with Q = q^2.
        Q = Surd(R(3, 8), R(1, 4))                      # (3 + 2 sqrt2)/8
        residual = Surd(4) * Q * Q - Surd(3) * Q + Surd(R(1, 16))
        self.assertTrue(residual.is_zero())
        q = Surd(R(1, 2), R(1, 4))                      # (2 + sqrt2)/4
        self.assertTrue((q * q - Q).is_zero())

    def test_third_step_binds_at_the_aligned_endpoint(self):
        # The paper brackets q_dagger in (0.853, 0.8532); the curve endpoint
        # (2 + sqrt2)/4 is strictly larger, so at c = 1 the third step binds.
        # (2 + sqrt2)/4 > 8532/10000  <=>  2 > (34128/10000 - 2)^2.
        rhs = (R(34128, 10000) - 2) ** 2
        self.assertGreater(2, rhs)

    def test_aligned_elimination_without_numerical_root_evaluation(self):
        import sympy as sp
        from tail_lemmas import third_step_curve

        with patch.object(sp, "N", side_effect=AssertionError("numeric root evaluation")):
            report = third_step_curve()
        self.assertTrue(report["irreducible"])
        self.assertTrue(report["divisible_by_aligned_sextic"])
        self.assertEqual(report["degree_t"], 4)
        self.assertEqual(report["cofactor_degree"], 10)
        self.assertEqual(report["cofactor_roots_near_q_dagger"], 0)

    def test_endpoint_ball_never_binds_on_the_curve(self):
        # b_inf(q, c) <= q  <=>  q <= c. Verify the strict inequality exactly.
        for m in MS:
            q, _, c = curve_point(R(m))
            self.assertLess(q, c, m)


class FourthStepLadder(unittest.TestCase):
    """Exact checks for the ladder rungs above the former cutoff 83/100."""

    horizon = 4
    rows = LADDER

    @classmethod
    def _blocks(cls, q_hat, numerators, denominator):
        matrices = interpolation_matrices(q_hat * q_hat, cls.horizon)
        combined = zeros(cls.horizon + 1)
        for numerator, matrix in zip(numerators, matrices):
            add_scaled(combined, R(numerator, denominator), matrix)
        r = combined[0][0]
        f = combined[0][1:]
        h = [row[1:] for row in combined[1:]]
        return r, f, h

    @classmethod
    def _g(cls):
        return [R(0)] * (cls.horizon - 1) + [R(1, 2)]

    def test_rungs_chain_and_reach_the_aligned_endpoint(self):
        self.assertEqual(LADDER[0][0], R(83, 100))      # the former top cutoff
        for lower, upper in zip(LADDER, LADDER[1:]):
            self.assertEqual(lower[1], upper[0])
        top = LADDER[-1][1]
        # (2 + sqrt2)/4 < top  <=>  sqrt2 < 4*top - 2  <=>  2 < (4*top - 2)^2
        self.assertGreater((4 * top - 2) ** 2, 2)

    def test_multiplier_matrix_is_positive_definite(self):
        for q_lo, q_hat, _, numerators, denominator in self.rows:
            _, _, h = self._blocks(q_hat, numerators, denominator)
            for size in range(1, self.horizon + 1):
                block = [row[:size] for row in h[:size]]
                self.assertGreater(_determinant(block), 0, (q_lo, size))

    def test_bound_decreases_in_the_angle(self):
        # U_k is affine in c with slope 2 f' H^-1 g; the certificate is
        # evaluated at the smallest admissible c only if that slope is < 0.
        for q_lo, q_hat, _, numerators, denominator in self.rows:
            _, f, h = self._blocks(q_hat, numerators, denominator)
            self.assertLess(
                sum(a * b for a, b in zip(f, solve(h, self._g()))), 0, q_lo)

    def test_step_stays_below_the_first_step_bound(self):
        for q_lo, q_hat, c_star, numerators, denominator in self.rows:
            r, f, h = self._blocks(q_hat, numerators, denominator)
            g = self._g()
            hif, hig = solve(h, f), solve(h, g)
            bound = (sum(a * b for a, b in zip(f, hif)) - r
                     + sum(a * b for a, b in zip(g, hig))
                     + 2 * c_star * sum(a * b for a, b in zip(f, hig)))
            self.assertLess(bound, q_lo, q_hat)

    def test_rational_angle_cutoff_is_a_valid_lower_bound(self):
        # Each rung is verified at c_star; the claim is for every c above
        # c_dagger(q_lo), so c_star must not exceed that algebraic number.
        for q_lo, _, c_star, _, _ in self.rows:
            self.assertTrue(exact_angle(q_lo).at_least(c_star), q_lo)


class ThirdStepLadder(FourthStepLadder):
    """The band 31/40 <= q <= 797/1000 left over below the angular cut."""

    horizon = 3
    rows = THIRD_LADDER

    def test_rungs_chain_and_reach_the_aligned_endpoint(self):
        # This ladder meets the k >= 3 tail lemma at 31/40 and must reach 4/5,
        # where the exact third-step support of thm:angular-finite takes over.
        self.assertEqual(THIRD_LADDER[0][0], R(31, 40))
        for lower, upper in zip(THIRD_LADDER, THIRD_LADDER[1:]):
            self.assertEqual(lower[1], upper[0])
        self.assertGreaterEqual(THIRD_LADDER[-1][1], R(4, 5))

    def test_exact_angle_agrees_with_the_rational_parameterization(self):
        for m in ("1/6", "1/5", "3/17"):
            q, _, c = curve_point(R(m))
            value = exact_angle(q)
            self.assertEqual(value.b, 0)          # rational on the curve
            self.assertEqual(value.a, c)


class HorizonCoverage(unittest.TestCase):
    """No factor in the theorem's range is left to an unchecked horizon.

    Each instrument of the sufficiency proof is verified in isolation
    elsewhere: the tail lemma by exact root counts on closed intervals, the
    two ladders by their own rung, definiteness and monotonicity tests. What
    this regression checks is the relation between them, which the proof
    states in prose: that the tail segments tile the factor range, and that
    the exact supports and the ladders jointly close every horizon each
    segment leaves open.
    """

    THEOREM_RANGE = (R(1, 2), R(1067, 1250))
    # Factor at which thm:angular-finite supplies the exact support itself.
    EXACT_SUPPORT_FROM = {2: R(1, 2), 3: R(4, 5)}
    LADDERS = {3: THIRD_LADDER, 4: LADDER}

    @staticmethod
    def _segments():
        from tail_lemmas import CASES
        return [(horizon, R(int(lo.p), int(lo.q)), R(int(hi.p), int(hi.q)))
                for horizon, _, lo, hi in CASES]

    @staticmethod
    def _covers(intervals, low, high):
        """Do these closed intervals cover [low, high] without a gap?"""
        reach = low
        for start, stop in sorted(intervals):
            if start > reach:
                return False
            reach = max(reach, stop)
        return reach >= high

    def _covering_intervals(self, step):
        intervals = []
        exact = self.EXACT_SUPPORT_FROM.get(step)
        if exact is not None:
            intervals.append((exact, self.THEOREM_RANGE[1]))
        ladder = self.LADDERS.get(step)
        if ladder is not None:
            intervals.append((ladder[0][0], ladder[-1][1]))
        return intervals

    def test_tail_segments_tile_the_theorem_range(self):
        segments = self._segments()
        self.assertEqual(segments[0][1], self.THEOREM_RANGE[0])
        self.assertEqual(segments[-1][2], self.THEOREM_RANGE[1])
        for lower, upper in zip(segments, segments[1:]):
            self.assertEqual(lower[2], upper[1])

    def test_every_horizon_below_a_tail_segment_is_covered(self):
        # The tail lemma of a segment bounds its own horizon and all later
        # ones; the first step attains the bound. Everything strictly between
        # must come from an exact support or a ladder, over the whole segment.
        for horizon, low, high in self._segments():
            for step in range(2, horizon):
                self.assertTrue(
                    self._covers(self._covering_intervals(step), low, high),
                    (horizon, low, high, step))

    def test_a_shortened_ladder_is_rejected(self):
        shortened = THIRD_LADDER[:-1]
        with patch.object(self, "LADDERS", {3: shortened, 4: LADDER}):
            _, low, high = self._segments()[1]
            self.assertFalse(self._covers(self._covering_intervals(3), low, high))


def _determinant(matrix):
    from test_all_future_math import determinant
    return determinant(matrix)


if __name__ == "__main__":
    unittest.main()
