"""Exact-rational regressions for the sharp second-future backward bound.

Universal proofs are in app_two_step.tex. These tests check the algebra and
attaining maps without a numerical optimizer; finite samples are not proofs.
"""

from fractions import Fraction as Q
from random import Random
import unittest


def add(x, y):
    return tuple(a + b for a, b in zip(x, y))


def scale(a, x):
    return tuple(a * b for b in x)


def norm2(x):
    return sum(a * a for a in x)


def scalar_bound(q):
    return q * (1 + q) / (1 + 2 * q)


def general_bound(q):
    return scalar_bound(q) if q <= Q(1, 2) else q * q + Q(1, 8)


def affine_bound(q):
    return q - q * q if q <= Q(1, 4) else q * q + Q(1, 8)


def constraints(q, x, y):
    direction = (Q(1),) + (Q(0),) * (len(x) - 1)
    return (
        norm2(x) - q * q,
        norm2(add(y, scale(-1, x))) - q * q * norm2(x),
        norm2(y) - q * q * norm2(add(x, direction)),
    )


def certificate_terms(q, x, y, high):
    direction = (Q(1),) + (Q(0),) * (len(x) - 1)
    c0, c1, c2 = constraints(q, x, y)
    middle = add(y, scale(Q(-1, 2), x))
    if high:
        return (
            norm2(add(middle, scale(q * q, direction))) / (2 * q * q),
            -(c1 + c2) / (4 * q * q),
            -(4 * q * q - 1) * c0 / (8 * q * q),
        )
    return (
        norm2(add(middle, scale(q / 2, direction))) / q,
        (1 - 4 * q * q)
        * norm2(add(x, scale(q / (1 + 2 * q), direction))) / (4 * q),
        -(c1 + c2) / (2 * q),
    )


def planar_map(off_diagonal):
    # A = [[-1/4, -b], [b, -1/4]], F(z) = A(z + (1,0)).
    return lambda z: (
        -(z[0] + 1) / 4 - off_diagonal * z[1],
        off_diagonal * (z[0] + 1) - z[1] / 4,
    )


class TwoStepTests(unittest.TestCase):
    def test_low_sum_of_squares_identity_off_feasible_set(self):
        rng = Random(90210)
        for dim in (1, 2, 5):
            for q in (Q(1, 7), Q(1, 2), Q(4, 5)):
                for _ in range(10):
                    x = tuple(Q(rng.randint(-9, 9), 7) for _ in range(dim))
                    y = tuple(Q(rng.randint(-9, 9), 11) for _ in range(dim))
                    self.assertEqual(sum(certificate_terms(q, x, y, False)),
                                     scalar_bound(q) + y[0])

    def test_high_sum_of_squares_identity_off_feasible_set(self):
        rng = Random(90211)
        for dim in (1, 2, 5):
            for q in (Q(1, 7), Q(1, 2), Q(4, 5)):
                for _ in range(10):
                    x = tuple(Q(rng.randint(-9, 9), 7) for _ in range(dim))
                    y = tuple(Q(rng.randint(-9, 9), 11) for _ in range(dim))
                    self.assertEqual(sum(certificate_terms(q, x, y, True)),
                                     q * q + Q(1, 8) + y[0])

    def test_scalar_v_shaped_attainment_all_factors(self):
        for q in (Q(1, 10), Q(1, 4), Q(1, 2), Q(3, 4), Q(99, 100)):
            a = -q / (1 + 2 * q)
            f = lambda t: q * abs(t - a) - scalar_bound(q)
            self.assertEqual(f(Q(-1)), 0)
            self.assertEqual(f(Q(0)), a)
            self.assertEqual(f(a), -scalar_bound(q))
            # Absolute value is 1-Lipschitz; these checks catch witness typos.
            grid = [Q(j, 5) for j in range(-10, 11)] + [a]
            for s in grid:
                for t in grid:
                    self.assertLessEqual(abs(f(s) - f(t)), q * abs(s - t))
            for dim in (1, 2, 5):
                x = (a,) + (Q(0),) * (dim - 1)
                y = (f(a),) + (Q(0),) * (dim - 1)
                self.assertTrue(all(c <= 0 for c in constraints(q, x, y)))
                if q <= Q(1, 2):
                    self.assertEqual(certificate_terms(q, x, y, False), (0, 0, 0))

    def test_planar_rotations_attain_affine_and_general_bounds(self):
        zero = (Q(0), Q(0))
        for q, b in ((Q(5, 16), Q(3, 16)),
                     (Q(13, 20), Q(3, 5)), (Q(25, 28), Q(6, 7))):
            self.assertEqual(q * q, Q(1, 16) + b * b)
            f = planar_map(b)
            self.assertEqual(f((Q(-1), Q(0))), zero)
            x, y = f(zero), f(f(zero))
            self.assertEqual(constraints(q, x, y), (0, 0, 0))
            self.assertEqual(-y[0], affine_bound(q))
            for z in ((Q(1), Q(2)), (Q(-3), Q(5))):
                self.assertEqual(norm2(add(f(z), scale(-1, x))), q * q * norm2(z))
            if q >= Q(1, 2):
                self.assertEqual(-y[0], general_bound(q))
                self.assertEqual(certificate_terms(q, x, y, True), (0, 0, 0))

    def test_small_factor_affine_attainment(self):
        for q in (Q(1, 20), Q(1, 8), Q(1, 4)):
            f = lambda z: -q * (z + 1)
            self.assertEqual(f(Q(-1)), 0)
            self.assertEqual(-f(f(Q(0))), affine_bound(q))

    def test_strict_nonlinear_advantage_below_half(self):
        for numerator in range(1, 50):
            q = Q(numerator, 100)
            self.assertGreater(general_bound(q), affine_bound(q))
        for q in (Q(1, 2), Q(3, 4), Q(99, 100)):
            self.assertEqual(general_bound(q), affine_bound(q))

    def test_dimension_separation_above_half(self):
        for numerator in range(1, 51):
            q = Q(numerator, 100)
            self.assertEqual(general_bound(q), scalar_bound(q))
        for numerator in range(51, 100):
            q = Q(numerator, 100)
            self.assertGreater(general_bound(q), scalar_bound(q))

    def test_certificate_signs_on_feasible_nonlinear_examples(self):
        for q in (Q(1, 5), Q(1, 2), Q(4, 5)):
            for kink in (Q(-3, 4), Q(-1, 4), Q(1, 3)):
                f = lambda t: q * (abs(t - kink) - abs(-1 - kink))
                x, y = (f(Q(0)),), (f(f(Q(0))),)
                self.assertTrue(all(c <= 0 for c in constraints(q, x, y)))
                terms = certificate_terms(q, x, y, q >= Q(1, 2))
                self.assertTrue(all(term >= 0 for term in terms))
                self.assertLessEqual(-y[0], general_bound(q))

    def test_exact_decision_flip_beyond_both_baseline_regions(self):
        q, offset = Q(25, 28), Q(9, 10)
        f = planar_map(Q(6, 7))
        first, second = f((Q(0), Q(0))), f(f((Q(0), Q(0))))
        self.assertEqual(second, (Q(-723, 784), Q(3, 7)))
        self.assertGreater(offset - q, 0)  # minimum margin on first-future ball
        self.assertGreater(offset - q / (1 + q), 0)  # endpoint ball
        self.assertGreater(first[0] + offset, 0)
        self.assertEqual(second[0] + offset, Q(-87, 3920))
        # Equality with the attained two-step support is also unsafe.
        self.assertEqual(second[0] + general_bound(q), 0)

    def test_first_step_constraints_alone_are_insufficient(self):
        q = Q(1, 3)
        # Consecutive-increment inequalities allow x=-q, y=-q-q^2.
        # No single compatible map can realize this chain: C2 is positive.
        x, y = (-q,), (-q - q * q,)
        c0, c1, c2 = constraints(q, x, y)
        self.assertEqual(c0, 0)
        self.assertEqual(c1, 0)
        self.assertGreater(c2, 0)
        self.assertGreater(-y[0], general_bound(q))


if __name__ == "__main__":
    unittest.main()
