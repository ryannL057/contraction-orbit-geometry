"""Exact-rational checks for the all-future backward threshold.

Analytic proofs and interval coverage are in app_all_future.tex. No numerical
SDP solver is trusted by these tests; all matrix entries and determinants are
checked with fractions. Finite regression cases do not replace the proof.
"""

from fractions import Fraction as Q
import unittest


def zeros(n):
    return [[Q(0) for _ in range(n)] for _ in range(n)]


def outer(x):
    return [[a * b for b in x] for a in x]


def add_scaled(matrix, coefficient, other):
    for i in range(len(matrix)):
        for j in range(len(matrix)):
            matrix[i][j] += coefficient * other[i][j]


def interpolation_matrices(q_squared, horizon):
    n = horizon + 1
    basis = [[Q(int(i == j)) for j in range(n)] for i in range(n)]
    zero = [Q(0)] * n
    inputs = [[-v for v in basis[0]], zero] + basis[1:horizon]
    outputs = [zero] + basis[1:]
    matrices = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = [a - b for a, b in zip(inputs[i], inputs[j])]
            dy = [a - b for a, b in zip(outputs[i], outputs[j])]
            matrix = outer(dy)
            add_scaled(matrix, -q_squared, outer(dx))
            matrices.append(matrix)
    return matrices


def dual_matrix(q_squared, horizon, bound, multipliers):
    matrix = zeros(horizon + 1)
    for coefficient, constraint in zip(multipliers, interpolation_matrices(q_squared, horizon)):
        add_scaled(matrix, coefficient, constraint)
    matrix[0][0] += bound
    matrix[0][horizon] += Q(1, 2)
    matrix[horizon][0] += Q(1, 2)
    return matrix


def determinant(matrix):
    matrix = [row[:] for row in matrix]
    result = Q(1)
    for col in range(len(matrix)):
        pivot_row = next((i for i in range(col, len(matrix)) if matrix[i][col]), None)
        if pivot_row is None:
            return Q(0)
        if pivot_row != col:
            matrix[col], matrix[pivot_row] = matrix[pivot_row], matrix[col]
            result = -result
        pivot = matrix[col][col]
        result *= pivot
        for row in range(col + 1, len(matrix)):
            factor = matrix[row][col] / pivot
            for j in range(col + 1, len(matrix)):
                matrix[row][j] -= factor * matrix[col][j]
    return result


def third_parameters(t):
    a = 12 * t * t + 4 * t + 1
    b = a + 6 * t
    g = 24 * t**3 + 20 * t * t + 4 * t - 1
    q_squared = a / 3
    bound = (24 * t**3 + 18 * t * t + 4 * t + 1) / 3
    multipliers = (
        2 * t * (6 * t * t + 4 * t + 1) / a,
        g / (2 * a * b), 3 * (4 * t + 1) / (2 * a * b),
        (4 * t + 1) / (2 * a), Q(0), 3 * (t + 1) / (a * b),
    )
    return q_squared, bound, multipliers, a, b, g


def tail_bound(q, k):
    if q**(k + 1) <= 1 - q:
        return q * (1 + q**k) / (1 + q)
    return Q(1, 2) + q**(2 * k + 2) / (2 * (1 - q * q))


def root_polynomial(q):
    return 108*q**6 - 99*q**4 + 108*q**3 - 106*q*q + 28*q - 3


FOURTH_WEIGHTS = tuple(Q(v, 1000) for v in (290, 28, 114, 306, 333, 29, 29, 348, 114, 439))
FOURTH_INTEGER_MATRIX = (
    (14592, -1008, -4104, -11016, 24500),
    (-1008, 3741, -3789, 2683, -1421),
    (-4104, -3789, 6847, -1248, -5586),
    (-11016, 2683, -1248, 13602, -21511),
    (24500, -1421, -5586, -21511, 43512),
)


class AllFutureTests(unittest.TestCase):
    def test_third_step_gram_identity(self):
        for t in (Q(3, 20), Q(1, 6), Q(1, 5), Q(1, 4), Q(27, 100)):
            q2, bound, weights, a, b, g = third_parameters(t)
            h1 = [q2, -(2*t+1), Q(1), Q(0)]
            h2 = [(2*t+1)*q2, -(4*t*t+2*t+1-q2), Q(0), Q(1)]
            alpha = 2*(t+1)/(3*(2*t+1))
            h = [x-alpha*y for x, y in zip(h2, h1)]
            expected = zeros(4)
            add_scaled(expected, 9*(2*t+1)/(2*a*b), outer(h))
            add_scaled(expected, g/(2*a*b*(2*t+1)), outer(h1))
            self.assertEqual(dual_matrix(q2, 3, bound, weights), expected)
            self.assertTrue(all(w >= 0 for w in weights))
            self.assertGreater(g, 0)

    def test_third_step_rotation_gram_attains(self):
        for t in (Q(1, 6), Q(1, 5), Q(1, 4)):
            q2, bound, _, _, _, _ = third_parameters(t)
            real = [Q(1), t, 2*t*t-q2+t, -bound]
            imaginary = [Q(0), Q(1), 2*t+1, 4*t*t-q2+2*t+1]
            gram = outer(real)
            add_scaled(gram, q2-t*t, outer(imaginary))
            self.assertGreater(q2-t*t, 0)
            for matrix in interpolation_matrices(q2, 3):
                self.assertEqual(sum(matrix[i][j]*gram[i][j] for i in range(4) for j in range(4)), 0)
            self.assertEqual(-gram[0][3], bound)

    def test_fourth_step_certificate_matrix(self):
        matrix = dual_matrix(Q(36, 49), 4, Q(21, 25), FOURTH_WEIGHTS)
        self.assertEqual(matrix, [[Q(x, 49000) for x in row] for row in FOURTH_INTEGER_MATRIX])
        self.assertTrue(all(w >= 0 for w in FOURTH_WEIGHTS))

    def test_fourth_step_positive_definiteness_is_exact(self):
        integer_matrix = [[Q(x) for x in row] for row in FOURTH_INTEGER_MATRIX]
        minors = [determinant([row[:k] for row in integer_matrix[:k]]) for k in range(1, 6)]
        self.assertEqual(minors, [14592, 53572608, 62963404992, 6792297213120, 6106503711280])
        self.assertTrue(all(value > 0 for value in minors))

    def test_critical_root_bracket_and_two_step_separation(self):
        lo, hi = Q(853, 1000), Q(2133, 2500)
        self.assertLess(root_polynomial(lo), 0)
        self.assertGreater(root_polynomial(hi), 0)
        self.assertLess(hi*hi + Q(1, 8), hi)
        self.assertLess(hi, Q(6, 7))
        for q in (lo, hi, Q(4, 5), Q(9, 10)):
            d = 54*q - 27*q*q - 7
            self.assertGreater(d, 0)
            self.assertEqual(4*(9*q*q-2)**3-d*d, 27*root_polynomial(q))

    def test_third_certificate_regime(self):
        t = Q(3, 20)
        q2, _, _, _, _, g = third_parameters(t)
        self.assertLess(q2, Q(16, 25))
        self.assertEqual(g, Q(131, 1000))

    def test_low_q_tail_regime_endpoint(self):
        q = Q(2, 3)
        self.assertLessEqual(q**3, 1-q)
        self.assertLessEqual(tail_bound(q, 2), q)

    def test_middle_interval_convex_polynomial_endpoints(self):
        values = [q**8-(2*q-1)*(1-q*q) for q in (Q(2, 3), Q(4, 5))]
        self.assertEqual(values, [Q(-959, 6561), Q(-18839, 390625)])
        for q in (Q(2, 3), Q(3, 4), Q(4, 5)):
            self.assertGreater(56*q**6+12*q-2, 0)
            self.assertLessEqual(tail_bound(q, 3), q)

    def test_high_interval_tail_cutoffs(self):
        self.assertEqual(tail_bound(Q(21, 25), 4), Q(44756052853201, 56152343750000))
        self.assertLess(tail_bound(Q(21, 25), 4), Q(4, 5))
        self.assertEqual(tail_bound(Q(6, 7), 5), Q(5848960573, 7344356474))
        self.assertLess(tail_bound(Q(6, 7), 5), Q(21, 25))

    def test_first_step_attainment_and_strict_margin(self):
        for q in (Q(1, 3), Q(4, 5), Q(17, 20)):
            f = lambda z: -q*(z+1)
            self.assertEqual(f(Q(-1)), 0)
            self.assertEqual(f(Q(0)), -q)
            self.assertEqual(f(Q(0))+q, 0)
            self.assertGreater(f(Q(0))+q+Q(1, 100), 0)

    def test_same_map_without_orbit_pair_has_larger_secant(self):
        for q in (Q(1, 10), Q(1, 2), Q(3, 4), Q(9, 10)):
            f = lambda z: 1+q*abs(z-1)
            a, b = Q(0), Q(1)
            self.assertNotEqual(f(a), b)
            total = Q(0)
            for k in range(1, 9):
                a, b = f(a), f(b)
                self.assertEqual(b-a, -q**k)
                total += b-a
                self.assertEqual(-total, q*(1-q**k)/(1-q))
            two_step = q*(1+q)/(1+2*q) if q <= Q(1, 2) else q*q+Q(1, 8)
            self.assertLess(two_step, q+q*q)


if __name__ == "__main__":
    unittest.main()
