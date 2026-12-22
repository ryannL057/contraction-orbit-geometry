"""Exact checks for the derived Section 6/S1 consequences.

These examples check the new formulas and their reference points. The uniform
bounds follow analytically from Theorem 2 and Corollary 1; these finite checks
do not replace those proofs or evaluate a computational application.
"""
import unittest
import sympy as s


class DecisionConsequenceTests(unittest.TestCase):
    def test_cached_cosine_uses_one_fixed_class_pair(self):
        # Scores (z, 0): the current winner at v=1 was the loser at u=-1.
        u, v, L = s.Integer(-1), s.Integer(1), s.Integer(1)
        d = v-u
        fixed_pair_cosine = (v-u)/(L*d)
        changing_winner_gap_cosine = (abs(v)-abs(u))/(L*d)
        self.assertEqual(fixed_pair_cosine, 1)
        self.assertEqual(changing_winner_gap_cosine, 0)

    def test_three_step_window_does_not_allow_permanent_stopping(self):
        # F(z)=q(z+1), u=-1, v=0, a=-1: every finite classical bound is attained.
        q = s.Rational(4, 5)
        margin = s.Integer(2)
        x = s.Integer(0)
        for horizon in range(1, 5):
            x = q*(x+1)
            classical_window = sum(q**k for k in range(1, horizon+1))
            self.assertEqual(x, classical_window)
            if horizon <= 3:
                self.assertGreater(margin-x, 0)
            else:
                self.assertLess(margin-x, 0)
        self.assertEqual(sum(q**k for k in range(1, 4)), s.Rational(244, 125))

    def test_prefix_example_parameterization_and_gap(self):
        q, t = s.Rational(2, 3), s.Integer(0)
        Q = q*q
        W = q*s.sqrt(4*Q+4*t+1)
        c = (2*Q-4*t*t-t)/W
        b = Q*(2*Q+3*t+1)/W
        M = s.Matrix([[1+2*t, -1], [-1, 2]])/(2*W)
        kappa = s.Rational(9, 40)*(3-s.sqrt(5))
        self.assertEqual(W, s.Rational(10, 9))
        self.assertEqual(c, s.Rational(4, 5))
        self.assertEqual(b, s.Rational(34, 45))
        self.assertEqual(s.simplify((M-kappa*s.eye(2)).det()), 0)
        self.assertTrue(kappa.is_positive)
        self.assertTrue(s.simplify(s.trace(M)-2*kappa).is_positive)
        a = s.Matrix([s.Rational(4, 5), s.Rational(3, 5)])
        x_star = s.Matrix([0, -q])
        observed = -q*a
        distance2 = (observed-x_star).dot(observed-x_star)
        self.assertEqual(distance2, s.Rational(16, 45))
        correction = s.simplify(kappa*distance2)
        self.assertEqual(correction, s.Rational(2, 25)*(3-s.sqrt(5)))
        restart = -a.dot(observed)+q*s.sqrt(observed.dot(observed))
        self.assertEqual(restart, s.Rational(10, 9))
        self.assertTrue(correction.is_positive)
        self.assertGreater(restart, b)
        self.assertTrue(s.simplify(b-correction).is_positive)

    def test_prefix_observations_have_a_global_affine_witness(self):
        q = s.Rational(2, 3)
        e = s.Matrix([1, 0])
        a = s.Matrix([s.Rational(4, 5), s.Rational(3, 5)])
        w = -q*a
        A = w*e.T
        F = lambda z: A*(z+e)
        zero = s.zeros(2, 1)
        self.assertEqual(F(-e), zero)
        self.assertEqual(F(zero), w)
        self.assertEqual(A.T*A, s.diag(q*q, 0))
        # The observed affine witness is feasible; no conditional optimality is claimed.
        self.assertEqual(-a.dot(F(w)), s.Rational(14, 45))

    def test_restarted_bound_has_same_target_centre_and_units(self):
        q, d = s.Rational(4, 5), s.Rational(7, 3)
        e = s.Matrix([1, 0])
        v = s.Matrix([5, -2])
        u = v-d*e
        a = -e
        F = lambda z: v+q*(z-u)
        w = F(v)
        X1 = (w-v)/d
        r = s.sqrt(X1.dot(X1))
        self.assertEqual(a.dot(X1)/r, -1)
        for j in (2, 3):
            target = v
            for _ in range(j):
                target = F(target)
            new_radius = r*sum(q**k for k in range(1, j))
            recentered = -a.dot(X1)+new_radius
            actual = -a.dot(target-v)/d
            self.assertEqual(actual, recentered)
            self.assertGreater(actual, new_radius)  # Omitting the offset is unsound.

    def test_reference_uncertainty_can_remove_a_spurious_penalty(self):
        exact = s.Matrix([0, -s.Rational(2, 3)])
        observed = exact
        approximation = exact+s.Matrix([s.Rational(1, 10), 0])
        error = s.Rational(1, 10)
        apparent_distance = s.sqrt((observed-approximation).dot(observed-approximation))
        self.assertGreater(apparent_distance, 0)
        self.assertEqual(max(s.Integer(0), apparent_distance-error), 0)
        self.assertEqual((observed-exact).dot(observed-exact), 0)


if __name__ == '__main__':
    unittest.main()
