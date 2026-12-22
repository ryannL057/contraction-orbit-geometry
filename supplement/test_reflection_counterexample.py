"""The reflection verifier must reject a wrong value, bound or parameter.

A verifier that only confirms the published numbers proves little, so each
test below moves one constant and requires the check to fail.
"""

import unittest
from unittest.mock import patch

import sympy as sp

import reflection_counterexample as rc


class ReflectionCounterexampleTests(unittest.TestCase):
    def test_published_witness_passes(self):
        result = rc.verify()
        self.assertTrue(result["verified"])
        self.assertEqual(result["displacement"], "8/25")
        self.assertEqual(result["rotation_upper"], "3/10")
        self.assertEqual(result["separation"], "1/50")
        self.assertEqual(result["nonnegative_real_roots"], 0)
        self.assertEqual(result["coordinate_dimension"], 2)
        self.assertFalse(result["needs_interpolation"])
        self.assertEqual(result["orbit_displacements"], ["2/5", "32/125", "8/25"])

    def test_the_separation_is_the_exact_difference(self):
        result = rc.verify()
        gap = sp.Rational(result["displacement"]) - sp.Rational(result["rotation_upper"])
        self.assertEqual(gap, sp.Rational(result["separation"]))
        self.assertGreater(gap, 0)

    def test_an_overstated_displacement_is_rejected(self):
        with patch.object(rc, "DISPLACEMENT", rc.R(9, 25)):
            with self.assertRaises(AssertionError):
                rc.verify()

    def test_a_rotation_bound_below_the_true_maximum_is_rejected(self):
        # b_3(2/5, 9/10) is about 0.2960, so 29/100 is false and the exact root
        # count has to catch it rather than the arithmetic downstream.
        with patch.object(rc, "ROTATION_UPPER", rc.R(29, 100)):
            with self.assertRaises(AssertionError):
                rc.verify()

    def test_a_larger_factor_no_longer_separates(self):
        # At q = 9/10 the manuscript proves b_3 IS the support, so the same
        # reflection cannot beat it. Move every downstream constant to the
        # values that factor produces, so the root count is what has to object.
        with patch.multiple(rc, Q=rc.R(9, 10), DISPLACEMENT=rc.R(9, 10),
                            SEPARATION=rc.R(3, 5)):
            with self.assertRaises(AssertionError) as caught:
                rc.verify()
        self.assertIn("root", str(caught.exception))

    def test_the_separation_is_an_angular_effect(self):
        # The body claims two degenerate cases. Without the direction the
        # rotation family already attains the chained length bound, and at
        # c = 1 the reflection coincides with the theta = pi rotation.
        result = rc.verify()
        chained = sp.Rational(result["chained_length_bound"])
        self.assertEqual(chained, sum(sp.Rational(2, 5)**j for j in range(1, 4)))
        self.assertLess(sp.Rational(result["reflection_length_squared"]), chained**2)
        self.assertTrue(result["aligned_case_equals_theta_pi_rotation"])
        # The displacement along a beats every rotation, yet its length does not.
        self.assertGreater(sp.Rational(result["displacement"]),
                           sp.Rational(result["rotation_upper"]))
        self.assertLess(sp.sqrt(sp.Rational(result["reflection_length_squared"])), chained)

    def test_a_mismatched_radicand_is_rejected(self):
        with patch.object(rc, "RADICAND", 20):
            with self.assertRaises(AssertionError):
                rc.verify()


class NearExtremalConstantTests(unittest.TestCase):
    """Corollary 1 prints one closed-form constant; check it symbolically."""

    def test_two_step_constant_is_the_smallest_eigenvalue(self):
        t = sp.symbols("t", real=True)
        matrix = sp.Matrix([[1 + 2 * t, -1], [-1, 2]])
        claimed = (3 + 2 * t - sp.sqrt((2 * t - 1) ** 2 + 4)) / 2
        smallest = min(matrix.eigenvals(),
                       key=lambda value: sp.N(value.subs(t, sp.Rational(1, 3))))
        self.assertEqual(sp.simplify(smallest - claimed), 0)
        self.assertEqual(sp.simplify(matrix.det() - (1 + 4 * t)), 0)

    def test_the_constant_vanishes_exactly_at_alignment(self):
        t = sp.symbols("t", real=True)
        claimed = (3 + 2 * t - sp.sqrt((2 * t - 1) ** 2 + 4)) / 2
        self.assertEqual(sp.simplify(claimed.subs(t, sp.Rational(-1, 4))), 0)
        for inside in (sp.Rational(-1, 5), sp.Rational(0), sp.Rational(1, 2)):
            self.assertGreater(sp.simplify(claimed.subs(t, inside)), 0)
        self.assertLess(sp.simplify(claimed.subs(t, sp.Rational(-3, 10))), 0)


if __name__ == "__main__":
    unittest.main()
