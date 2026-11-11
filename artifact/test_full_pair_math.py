"""Exact-rational regressions for full-pair information and target separation.

The analytic proofs are in body_full_pair.tex.
Finite checks below test constructions and implementation, not the universal theorems.
"""

from fractions import Fraction as Q
import unittest


def scalar_sets(q, u, v):
    """Ordered physical-coordinate fixed-point and closed-future intervals."""
    if not 0 <= q < 1:
        raise ValueError("q must lie in [0,1)")
    d = abs(v - u)
    s = Q(1) if v >= u else Q(-1)
    radius = q * d / (1 - q)
    endpoint = sorted((v - s * q * d / (1 + q), v + s * radius))
    future = sorted((v - s * q * d, v + s * radius))
    return endpoint, future


class FullPairTests(unittest.TestCase):
    def test_fixed_point_endpoints_and_witnesses(self):
        for q in (Q(0), Q(1, 4), Q(1, 2), Q(9, 10)):
            for u, v in ((Q(-1), Q(0)), (Q(4), Q(1)), (Q(2), Q(2))):
                endpoints, _ = scalar_sets(q, u, v)
                for z in (endpoints[0], sum(endpoints) / 2, endpoints[1]):
                    self.assertLessEqual(abs(z - v), q * abs(z - u))
                    if z == u:
                        self.assertEqual(u, v)
                        continue
                    a = (v - z) / (u - z)
                    self.assertLessEqual(abs(a), q)
                    self.assertEqual(z + a * (u - z), v)
                    self.assertEqual(z + a * (z - z), z)

    def test_affine_orbits_and_reflection(self):
        for q in (Q(1, 4), Q(1, 2), Q(9, 10)):
            for u, v in ((Q(-1), Q(0)), (Q(4), Q(1))):
                _, future = scalar_sets(q, u, v)
                for j in range(-10, 11):
                    a = q * Q(j, 10)
                    state = v
                    for _ in range(30):
                        self.assertLessEqual(future[0], state)
                        self.assertLessEqual(state, future[1])
                        state = v + a * (state - u)

    def test_nonlinear_nonmonotone_contractions(self):
        q, u, v = Q(3, 4), Q(-1), Q(0)
        _, future = scalar_sets(q, u, v)
        # Continuous piecewise affine maps; every slope has absolute value <=q.
        for left in (-q, Q(0), q):
            for right in (-q, Q(0), q):
                def mapping(x):
                    return (left if x < u else right) * (x - u)
                self.assertEqual(mapping(u), v)
                state = v
                for _ in range(40):
                    self.assertLessEqual(future[0], state)
                    self.assertLessEqual(state, future[1])
                    state = mapping(state)

    def test_backward_extreme_attained_after_one_step(self):
        q, d = Q(1, 2), Q(1)
        mapping = lambda x: -q * (x + d)
        self.assertEqual(mapping(-d), 0)
        self.assertEqual(mapping(Q(0)), -q * d)
        # At this boundary, finite-orbit safety needs a strict comparison.
        self.assertEqual(mapping(Q(0)) + q * d, 0)

    def test_forward_extreme_only_at_limit(self):
        q, d = Q(3, 4), Q(2)
        radius = q * d / (1 - q)
        state = Q(0)
        for horizon in range(1, 40):
            state = q * (state + d)
            self.assertEqual(state, d * sum(q**j for j in range(1, horizon + 1)))
            self.assertLess(state, radius)
        self.assertEqual(q * (radius + d), radius)

    def test_endpoint_acceptance_can_hide_a_finite_flip(self):
        endpoint, future = scalar_sets(Q(1, 2), Q(-1), Q(0))
        margin = lambda x: x + Q(2, 5)
        self.assertGreater(margin(endpoint[0]), 0)
        self.assertEqual(margin(Q(-1, 2)), Q(-1, 10))
        self.assertLess(margin(future[0]), 0)

    def test_same_full_orbit_guarantee_can_improve_on_norm_only(self):
        _, future = scalar_sets(Q(1, 2), Q(-1), Q(0))
        margin = lambda x: x + Q(3, 4)
        self.assertGreater(min(margin(x) for x in future), 0)
        self.assertLess(margin(Q(-1)), 0)  # norm-only ball's lower endpoint

    def test_two_dimensional_endpoint_and_next_ball_hull_fails(self):
        mapping = lambda x: (-x[1] / 2, (x[0] + 1) / 2)
        u, v = (Q(-1), Q(0)), (Q(0), Q(0))
        self.assertEqual(mapping(u), v)
        y1 = mapping(v)
        y2 = mapping(y1)
        self.assertEqual(y2, (Q(-1, 4), Q(1, 2)))
        fixed = (Q(-1, 5), Q(2, 5))
        self.assertEqual(mapping(fixed), fixed)
        support_y2 = -y2[0] + y2[1]
        # Squared comparisons avoid rounded sqrt(2) values.
        self.assertGreater(support_y2**2, Q(1, 2))
        self.assertGreater((3 * support_y2 + 1)**2, Q(8))
        # The map is q times an orthogonal rotation, so Lip(F)=q exactly.
        for x in ((Q(1), Q(2)), (Q(-3), Q(4))):
            delta = tuple(a - b for a, b in zip(mapping(x), mapping(v)))
            self.assertEqual(sum(t*t for t in delta), sum(t*t for t in x) / 4)

    def test_degenerate_sets(self):
        for q, u, v in ((Q(0), Q(-1), Q(2)), (Q(2, 3), Q(2), Q(2))):
            endpoint, future = scalar_sets(q, u, v)
            self.assertEqual(endpoint, [v, v])
            self.assertEqual(future, [v, v])


if __name__ == "__main__":
    unittest.main()
