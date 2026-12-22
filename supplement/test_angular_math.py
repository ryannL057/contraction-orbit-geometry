"""Exact checks for directional finite and all-future orbit support.

Only standard-library rational arithmetic is used. The continuous parameter
proofs are in app_angular.tex; finite regressions do not replace those proofs.
No numerical optimizer or floating-point PSD decision is trusted here.
"""

from fractions import Fraction as R
import unittest

from test_all_future_math import (
    add_scaled, determinant, interpolation_matrices, outer, zeros,
)


FOURTH_WEIGHTS = tuple(R(v, 1000) for v in
                       (247, 56, 99, 329, 278, 50, 36, 357, 106, 526))
FOURTH_CUTOFFS = (
    (R(41, 50), R(4, 5), R(799, 1000)),
    (R(413, 500), R(41, 50), R(407, 500)),
    (R(83, 100), R(413, 500), R(1651, 2000)),
)


def solve(matrix, rhs):
    rows = [list(row) + [v] for row, v in zip(matrix, rhs)]
    for k in range(len(rows)):
        pivot = rows[k][k]
        if not pivot:
            raise ValueError("zero pivot")
        rows[k] = [v / pivot for v in rows[k]]
        for j in range(len(rows)):
            if j != k:
                factor = rows[j][k]
                rows[j] = [a-factor*b for a, b in zip(rows[j], rows[k])]
    return [row[-1] for row in rows]


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def fourth_certificate(q):
    s = zeros(5)
    for weight, cm in zip(FOURTH_WEIGHTS, interpolation_matrices(q*q, 4)):
        add_scaled(s, weight, cm)
    h = [row[1:] for row in s[1:]]
    f = s[0][1:]
    g = [R(0), R(0), R(0), R(1, 2)]
    hf, hg = solve(h, f), solve(h, g)
    return h, dot(f, hf)-s[0][0]+dot(g, hg), 2*dot(f, hg)


def support_parameters(q, t, horizon):
    """Return angle numerator, support numerator, squared denominator."""
    Q = q*q
    if horizon == 2:
        return (2*Q-4*t*t-t, Q*(2*Q+3*t+1), Q*(4*Q+4*t+1))
    if horizon == 3:
        return (-12*t**3-4*t*t+(9*Q-1)*t+2*Q,
                Q*(3*Q*Q+5*Q*t-2*Q+8*t*t+3*t+1),
                Q*(9*Q*Q+12*Q*t-2*Q+12*t*t+4*t+1))
    raise ValueError("horizon must be 2 or 3")


def embedded_constraints(q2, horizon):
    # Formal vector basis: (e, reference x, actual X, actual Y, actual Z).
    result = []
    ids = [0] + list(range(2, horizon+2))
    for old in interpolation_matrices(q2, horizon):
        m = zeros(horizon+2)
        for i, ii in enumerate(ids):
            for j, jj in enumerate(ids):
                m[ii][jj] = old[i][j]
        result.append(m)
    return result


def deviation_form(h, deviations):
    size = len(deviations[0])
    return [[sum(h[i][j]*deviations[i][a]*deviations[j][b]
                 for i in range(len(h)) for j in range(len(h)))
             for b in range(size)] for a in range(size)]


class AngularTests(unittest.TestCase):
    def check_residual(self, residual, q2, t, constant):
        for i in range(len(residual)):
            for j in range(len(residual)):
                if i >= 2 or j >= 2:
                    self.assertEqual(residual[i][j], 0)
        self.assertEqual(residual[0][0]+2*t*residual[0][1]
                         +q2*residual[1][1], constant)

    def test_two_step_scaled_gram_identity(self):
        for q in (R(1, 2), R(4, 5), R(83, 100), R(9, 10)):
            for t in (R(-1, 4), R(0), R(1, 5), q):
                Q = q*q
                h = [[1+2*t, R(-1)], [R(-1), R(2)]]
                delta = [[R(0), R(-1), R(1), R(0)],
                         [Q, -(2*t+1), R(0), R(1)]]
                residual = deviation_form(h, delta)
                weights = (2*(Q+t), R(1), R(1))
                for w, cm in zip(weights, embedded_constraints(Q, 2)):
                    add_scaled(residual, -w, cm)
                # Subtract 2 <2Qe-(4t+1)x_ref, actual Y>.
                residual[0][3] -= 2*Q
                residual[3][0] -= 2*Q
                residual[1][3] += 4*t+1
                residual[3][1] += 4*t+1
                self.check_residual(residual, Q, t, 2*Q*(2*Q+3*t+1))
                self.assertEqual(determinant(h), 1+4*t)
                self.assertTrue(all(w >= 0 for w in weights))

    def test_third_step_scaled_gram_identity_and_minors(self):
        for q in (R(4, 5), R(83, 100), R(9, 10), R(99, 100)):
            Q = q*q
            for t in (R(3, 20), R(1, 4), R(1, 2), q):
                p, D = 2*t+1, 4*t*t+2*t+1-Q
                J, A = 12*t*t+4*t+1-3*Q, Q+4*t+1
                G, alpha = Q*Q+2*Q*t-Q+4*t*t, 2*Q*(3*t+1)
                h = [[p*G, -G, R(0)],
                     [-G, p*A-2*(Q+t), -A],
                     [R(0), -A, 3*Q+6*t+1]]
                weights = (Q*Q*(3*Q-1)+2*Q*t*(5*Q-1)+12*Q*t*t+8*t**3,
                           G, 2*(Q+t), 2*(Q+2*t)*(Q+t), R(0), A)
                delta = [[R(0), R(-1), R(1), R(0), R(0)],
                         [Q, -p, R(0), R(1), R(0)],
                         [p*Q, -D, R(0), R(0), R(1)]]
                residual = deviation_form(h, delta)
                for w, cm in zip(weights, embedded_constraints(Q, 3)):
                    add_scaled(residual, -w, cm)
                residual[0][4] -= (Q+2*t)*alpha
                residual[4][0] -= (Q+2*t)*alpha
                residual[1][4] += (Q+2*t)*J
                residual[4][1] += (Q+2*t)*J
                B = Q*(3*Q*Q+5*Q*t-2*Q+8*t*t+3*t+1)
                self.check_residual(residual, Q, t, 2*(Q+2*t)*B)
                self.assertEqual(determinant([row[:2] for row in h[:2]]), G*D*A)
                self.assertEqual(determinant(h), G*A*(Q+2*t)*J)
                if J >= 0:
                    self.assertGreater(h[0][0], 0)
                    self.assertTrue(all(w >= 0 for w in weights))

    def test_rotation_constraints_and_support(self):
        for q in (R(4, 5), R(83, 100), R(9, 10)):
            Q = q*q
            for t in (R(1, 4), R(1, 2), q):
                p, D = 2*t+1, 4*t*t+2*t+1-Q
                real = [R(1), t, p*t-Q, D*t-p*Q]
                imag = [R(0), R(1), p, D]
                gram = outer(real)
                add_scaled(gram, Q-t*t, outer(imag))
                for cm in interpolation_matrices(Q, 3):
                    self.assertEqual(sum(cm[i][j]*gram[i][j]
                                         for i in range(4) for j in range(4)), 0)
                J, alpha = 12*t*t+4*t+1-3*Q, 2*Q*(3*t+1)
                N, B, W2 = support_parameters(q, t, 3)
                self.assertEqual(W2, alpha*alpha+Q*J*J-2*alpha*J*t)
                self.assertEqual(N, alpha-J*t)
                self.assertEqual(B, -alpha*real[3]+J*gram[1][3])

    def test_fourth_certificate_positive_definite_exactly(self):
        h, _, _ = fourth_certificate(R(83, 100))
        lower = (R(3, 50), R(1, 250), R(1, 1000), R(7, 100000))
        for k, bound in enumerate(lower, 1):
            self.assertGreater(determinant([row[:k] for row in h[:k]]), bound)
        self.assertTrue(all(w > 0 for w in FOURTH_WEIGHTS))

    def test_fourth_cutoffs_cover_whole_parameter_box(self):
        left = R(4, 5)
        for qbar, floor, upper in FOURTH_CUTOFFS:
            self.assertEqual(floor, left)
            _, intercept, slope = fourth_certificate(qbar)
            self.assertLess(slope, 0)
            self.assertLess(intercept+slope*R(199, 200), upper)
            self.assertLess(upper, floor)
            left = qbar
        self.assertEqual(left, R(83, 100))

    def test_tail_young_bound_is_strictly_below_first_step(self):
        q, c, lam = R(83, 100), R(199, 200), R(1, 5)
        alpha, beta = q*q/(1-q*q), q/(1-q*q)
        radicand = 1-4*lam*alpha*c+4*lam*lam*alpha*alpha
        offset = -alpha*c+lam*(alpha*alpha+beta*beta)+q**10/(4*lam)
        gap = R(4, 5)-offset
        self.assertGreater(radicand, 0)
        self.assertGreater(gap, 0)
        self.assertGreater(gap*gap, beta*beta*radicand)
        self.assertEqual(radicand, R(53008969, 2419580250))
        self.assertLess(radicand, R(9, 400))
        self.assertLess(beta, R(267, 100))
        self.assertLess(offset, R(79, 200))
        self.assertEqual(R(79, 200)+R(267, 100)*R(3, 20), R(1591, 2000))
        self.assertLess(R(1591, 2000), R(4, 5))

    def test_three_dominant_horizons_with_exact_root_brackets(self):
        data = (
            (100, (-241272, -241271), (181222, 181223), (821, 822), (805, 806)),
            (30, (-220729, -220728), (195984, 195985), (840, 841), (835, 836)),
            (20, (-205922, -205921), (206531, 206532), (853, 854), (856, 857)),
        )
        q = R(83, 100)
        for m, t2, t3, b2, b3 in data:
            c = R(m*m-1, m*m+1)
            self.assertGreater(c, R(199, 200))
            for k, bracket, bounds in ((2, t2, b2), (3, t3, b3)):
                lo, hi = (R(v, 10**6) for v in bracket)
                self.assertLess(lo, hi)
                self.assertLess(hi, q)
                if k == 2:
                    self.assertGreater(lo, R(-1, 4))
                else:
                    self.assertGreater(lo, 0)
                    self.assertGreater(12*lo*lo+4*lo+1-3*q*q, 0)
                Nlo, Blo, Wlo = support_parameters(q, lo, k)
                Nhi, Bhi, Whi = support_parameters(q, hi, k)
                self.assertGreater(min(Nlo, Nhi, Blo, Bhi, Wlo, Whi), 0)
                self.assertGreater(Nlo*Nlo-c*c*Wlo, 0)
                self.assertLess(Nhi*Nhi-c*c*Whi, 0)
                self.assertGreater(Blo*Blo, R(bounds[0], 1000)**2*Wlo)
                self.assertLess(Bhi*Bhi, R(bounds[1], 1000)**2*Whi)
            if m == 100:
                self.assertLess(max(b2[1], b3[1]), 830)
            elif m == 30:
                self.assertGreater(b2[0], max(830, b3[1]))
            else:
                self.assertGreater(b3[0], max(830, b2[1]))

    def test_fully_rational_global_witnesses(self):
        q = R(83, 100)
        cases = ((30, 2, -7, 24, 25, R(4729537457, 5631250000), R(839, 1000)),
                 (20, 3, 16, 63, 65, R(23579199627417, 27531156250000), R(856, 1000)))
        for m, horizon, real, imag, den, exact, lower in cases:
            self.assertEqual(real*real+imag*imag, den*den)
            a = [R(m*m-1, m*m+1), R(2*m, m*m+1)]
            state = [R(0), R(0)]
            for _ in range(horizon):
                x, y = state[0]+1, state[1]
                state = [q*(real*x+imag*y)/den, q*(-imag*x+real*y)/den]
            self.assertEqual(-dot(a, state), exact)
            self.assertGreater(exact, lower)


class SecondStepRigidityTests(unittest.TestCase):
    """The second-step identity and the equality case it forces.

    Multiplying `eq:angular-two-identity` by 2*W_2 removes the only radical,
    so the whole check is rational once (t, sqrt(q^2 - t^2)) is q times a
    rational point of the unit circle. Rows are (q, cos, sin) with
    cos^2 + sin^2 = 1 and the resulting t = q*cos above -1/4.
    """

    POINTS = (
        (R(5, 8), R(3, 5), R(4, 5)),
        (R(1, 2), R(3, 5), R(4, 5)),
        (R(13, 16), R(5, 13), R(12, 13)),
        (R(25, 32), R(7, 25), R(24, 25)),
        (R(17, 20), R(15, 17), R(8, 17)),
        (R(5, 8), R(-7, 25), R(24, 25)),
    )
    STATES = (
        ([R(0), R(0), R(0)], [R(0), R(0), R(0)]),
        ([R(1, 3), R(-2, 7), R(5, 11)], [R(-3, 4), R(1, 6), R(2, 9)]),
        ([R(2, 5), R(1, 2), R(-1, 3)], [R(7, 8), R(-5, 6), R(1, 4)]),
    )

    @staticmethod
    def _trace(q, cosine, sine):
        t = q * cosine
        x = [t, q * sine, R(0)]
        y = [(2 * t + 1) * v for v in x]
        y[0] -= q * q
        return t, x, y

    def test_identity_is_exact(self):
        for q, cosine, sine in self.POINTS:
            self.assertEqual(cosine * cosine + sine * sine, 1)
            t, x, y = self._trace(q, cosine, sine)
            qq = q * q
            tilde = [2 * qq - (4 * t + 1) * x[0],
                     -(4 * t + 1) * x[1], -(4 * t + 1) * x[2]]
            for big_x, big_y in self.STATES:
                d1 = [a - b for a, b in zip(big_x, x)]
                d2 = [a - b for a, b in zip(big_y, y)]
                c01 = dot(big_x, big_x) - qq
                shifted = [big_x[0] + 1, big_x[1], big_x[2]]
                c02 = dot(big_y, big_y) - qq * dot(shifted, shifted)
                gap = [a - b for a, b in zip(big_x, big_y)]
                c12 = dot(gap, gap) - qq * dot(big_x, big_x)
                left = 2 * qq * (2 * qq + 3 * t + 1) + 2 * dot(tilde, big_y)
                right = ((1 + 2 * t) * dot(d1, d1) - 2 * dot(d1, d2)
                         + 2 * dot(d2, d2)
                         - 2 * (q * q + t) * c01 - c02 - c12)
                self.assertEqual(left, right, (q, cosine, big_x))

    def test_remainder_is_definite_away_from_alignment(self):
        # Leading principal minors of the quadratic matrix are 1+2t and 1+4t,
        # so it is positive definite exactly for t > -1/4, that is for c < 1.
        for q, cosine, _ in self.POINTS:
            t = q * cosine
            self.assertGreater(t, R(-1, 4))
            self.assertGreater(1 + 2 * t, 0)
            self.assertGreater(1 + 4 * t, 0)
            self.assertGreaterEqual(q * q + t, 0)       # multiplier 2(Q+t)

    def test_alignment_is_degenerate(self):
        # At t = -1/4 the second minor vanishes and the kernel is d2 = d1/2.
        t = R(-1, 4)
        self.assertEqual(1 + 4 * t, 0)
        d1, d2 = R(2), R(1)
        self.assertEqual((1 + 2 * t) * d1 * d1 - 2 * d1 * d2 + 2 * d2 * d2, 0)

    def test_scalar_and_planar_witnesses_coincide_at_one_half(self):
        # Theorem 2 records both attaining 3/8 at q = 1/2, so rigidity must
        # fail at c = 1: two different traces reach the same value.
        q = R(1, 2)
        self.assertEqual(q * q + R(1, 8), R(3, 8))
        self.assertEqual(q * (1 + q) / (1 + 2 * q), R(3, 8))


if __name__ == "__main__":
    unittest.main()
