"""Exact regression tests for the scalar extremal constructions in the paper."""

from __future__ import annotations

import unittest
from fractions import Fraction


def picard_radius(q: Fraction, increment: Fraction) -> Fraction:
    if not 0 <= q < 1:
        raise ValueError("q must lie in [0,1)")
    if increment < 0:
        raise ValueError("an increment norm cannot be negative")
    return q * increment / (1 - q)


def adaptive_qstar(
    normalised_margin: Fraction | None,
    increment: Fraction,
) -> Fraction:
    """Return q-star; ``None`` represents the constant-decoder margin +infinity."""
    if increment < 0:
        raise ValueError("an increment norm cannot be negative")
    if normalised_margin is None:
        return Fraction(1)
    if normalised_margin <= 0:
        raise ValueError("the current winner must have positive normalised margin")
    return normalised_margin / (normalised_margin + increment)


class CertificateConstructionTests(unittest.TestCase):
    def test_finite_orbit_is_open_and_closure_reaches_closed_radius(self) -> None:
        q = Fraction(1, 2)
        increment = Fraction(1)
        radius = picard_radius(q, increment)
        fixed_point = Fraction(1)
        current = Fraction(0)

        # F(x)=(x+1)/2 has predecessor -1, current state 0, and fixed point 1.
        state = current
        for _ in range(24):
            self.assertLess(abs(state - current), radius)
            state = (state + 1) / 2
        self.assertEqual(abs(fixed_point - current), radius)

    def test_every_point_of_compatible_ball_is_a_fixed_point_displacement(self) -> None:
        q_bar = Fraction(3, 5)
        increment = Fraction(7, 4)
        radius = picard_radius(q_bar, increment)
        for target in (Fraction(0), radius / 5, -radius / 2, radius, -radius):
            distance = abs(target)
            if distance == 0:
                q_target = Fraction(0)
                predecessor = -increment
                compatible_map = lambda _value: Fraction(0)
            else:
                q_target = distance / (increment + distance)
                direction = Fraction(1) if target > 0 else Fraction(-1)
                predecessor = -increment * direction
                compatible_map = (
                    lambda value, q=q_target, s=direction:
                    q * (s * value + increment) * s
                )
            self.assertLessEqual(q_target, q_bar)
            self.assertEqual(compatible_map(predecessor), 0)
            fixed_displacement = compatible_map(target)
            self.assertEqual(fixed_displacement, target)

    def test_ball_has_the_stated_chebyshev_radius(self) -> None:
        radius = Fraction(7, 5)
        for numerator in range(-20, 21):
            centre = Fraction(numerator, 4)
            loss = max(abs(radius - centre), abs(-radius - centre))
            self.assertGreaterEqual(loss, radius)
        self.assertEqual(max(abs(radius), abs(-radius)), radius)

    def test_affine_threshold_below_equal_and_above(self) -> None:
        state = Fraction(0)
        finite_orbit = []
        for _ in range(12):
            finite_orbit.append(state)
            state = (state + 1) / 2

        self.assertTrue(any(Fraction(4, 5) - value < 0 for value in finite_orbit))
        self.assertTrue(all(Fraction(1) - value > 0 for value in finite_orbit))
        self.assertEqual(Fraction(1) - Fraction(1), 0)  # tie only at the limit
        self.assertTrue(all(Fraction(6, 5) - value > 0 for value in finite_orbit))
        self.assertGreater(Fraction(6, 5) - Fraction(1), 0)

    def test_extremal_affine_orbit_realises_threshold_cases(self) -> None:
        # Exercise the extremal recurrence, not a comparison against itself.
        # The universal quantifier is proved analytically in the manuscript.
        state = Fraction(0)
        finite_orbit = [state]
        for _ in range(32):
            state = (state + 1) / 2
            finite_orbit.append(state)
        fixed_point = Fraction(1)
        cases = (
            (Fraction(4, 5), False, False),
            (Fraction(1), True, False),
            (Fraction(6, 5), True, True),
        )
        for margin, expected_finite, expected_closure in cases:
            with self.subTest(margin=margin):
                self.assertEqual(
                    all(margin - value > 0 for value in finite_orbit),
                    expected_finite,
                )
                self.assertEqual(margin - fixed_point > 0, expected_closure)

    def test_affine_threshold_is_uniform_not_pointwise(self) -> None:
        q_bar = Fraction(1, 2)
        increment = Fraction(1)
        radius = picard_radius(q_bar, increment)
        margin = Fraction(4, 5)
        predecessor = Fraction(-1)
        current = Fraction(0)

        # This constant map is compatible with the same observed (q_bar, v, d)
        # but is individually safe below the uniform threshold. A different
        # compatible rank-one map crosses, as tested in the three-case test.
        constant_map = lambda _value: current
        self.assertEqual(abs(current - predecessor), increment)
        self.assertEqual(constant_map(predecessor), current)
        self.assertEqual(constant_map(Fraction(-7)), constant_map(Fraction(9)))
        self.assertLess(margin, radius)
        state = current
        for _ in range(12):
            self.assertGreater(margin - state, 0)
            state = constant_map(state)

    def test_constant_decoder_qstar_convention(self) -> None:
        self.assertEqual(adaptive_qstar(None, Fraction(7, 3)), 1)
        self.assertEqual(
            adaptive_qstar(Fraction(3, 2), Fraction(1, 2)),
            Fraction(3, 4),
        )

    def test_one_picard_step_verifies_an_arbitrary_candidate(self) -> None:
        q = Fraction(1, 2)
        candidate = Fraction(0)
        picard_step = candidate / 2 + 1
        radius = picard_radius(q, abs(picard_step - candidate))
        boundary = Fraction(5, 2)
        self.assertGreater(boundary - picard_step, radius)

        state = picard_step
        for _ in range(20):
            self.assertLess(state, boundary)
            state = state / 2 + 1
        self.assertLess(Fraction(2), boundary)  # the exact fixed point

    def test_perturbation_radius_matching_construction(self) -> None:
        q = Fraction(1, 2)
        increment = Fraction(3)
        error = Fraction(1, 4)
        previous = -increment
        current = Fraction(0)

        def exact_map(value: Fraction) -> Fraction:
            return q * value + q * increment + error

        self.assertEqual(exact_map(previous) - error, current)
        state = current
        for horizon in range(1, 12):
            state = exact_map(state) + error
            expected = (1 - q**horizon) * (q * increment + 2 * error) / (1 - q)
            self.assertEqual(state, expected)
        self.assertEqual(
            picard_radius(q, increment) + 2 * error / (1 - q),
            (q * increment + 2 * error) / (1 - q),
        )

    def test_zero_factor_and_zero_increment_degeneracies(self) -> None:
        self.assertEqual(picard_radius(Fraction(0), Fraction(9)), 0)
        self.assertEqual(picard_radius(Fraction(3, 4), Fraction(0)), 0)

        error = Fraction(2, 7)
        # With q=d=0, opposite perturbations reproduce the current state and
        # then attain the theorem's unavoidable 2e displacement.
        exact_map = lambda _value: error
        current = exact_map(Fraction(0)) - error
        following = exact_map(current) + error
        self.assertEqual(current, 0)
        self.assertEqual(following, 2 * error)


if __name__ == "__main__":
    unittest.main()
