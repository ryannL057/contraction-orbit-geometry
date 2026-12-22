"""Exact certificate for the threshold 0.853 (Theorem 3).

Look straight back along the observed step (c = 1 in `supports`), in dimension two or
higher. The first next iterate can move back by q * d. Theorem 3 says that no later iterate
of any contraction with constant q can move back further exactly when q <= q_dagger, where
q_dagger is the root of

    P(q) = 108 q^6 - 99 q^4 + 108 q^3 - 106 q^2 + 28 q - 3

between 853/1000 and 2133/2500. The proof in Appendix B reduces this statement about all
maps, dimensions and times to a short list of comparisons between rational numbers.
`verify` recomputes every one of them with `fractions.Fraction`, so none depends on
floating-point rounding or on a numerical solver. The analytic steps that connect them
are in the paper.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations

BRACKET = (Q(853, 1000), Q(2133, 2500))

# Fourth step: for q <= 6/7 the backward motion is at most 21/25. The multipliers weigh
# the Lipschitz inequalities between the five observed and future input-output pairs, in
# the order 01, 02, 03, 04, 12, 13, 14, 23, 24, 34. They were found by a numerical search,
# but the check below does not trust that search.
FOURTH_STEP_Q = Q(6, 7)
FOURTH_STEP_BOUND = Q(21, 25)
FOURTH_STEP_MULTIPLIERS = tuple(Q(m, 1000) for m in (290, 28, 114, 306, 333, 29, 29, 348, 114, 439))


@dataclass(frozen=True)
class Check:
    subject: str
    claim: str
    holds: bool


def _exact(x) -> Q:
    """x as a fraction of Python integers, so that nothing computed from it is rounded."""
    top, bottom = (x if hasattr(x, "as_integer_ratio") else Q(x)).as_integer_ratio()
    return Q(int(top), int(bottom))


def sextic(q: Q) -> Q:
    """P(q). On [4/5, 1) it has the sign of (largest third-step motion) - q."""
    return 108 * q**6 - 99 * q**4 + 108 * q**3 - 106 * q**2 + 28 * q - 3


def tail(q: Q, k: int) -> Q:
    """Bound on the backward motion at step k and at every later step."""
    if q ** (k + 1) <= 1 - q:
        return q * (1 + q**k) / (1 + q)
    return Q(1, 2) + q ** (2 * k + 2) / (2 * (1 - q * q))


def rotation_third_step(q: Q, t: Q) -> Q:
    """Backward motion at step 3 of z -> q R (z + xi), where R is a rotation by an angle
    with q cos(angle) = t. This map sends u = -xi to v = 0."""
    return q * q * (1 + 3 * t) - t - 2 * t**2 - 4 * t**3


def certificate_matrix(q: Q, bound: Q, multipliers) -> list[list[Q]]:
    """The matrix N behind the fourth-step bound.

    Normalize u = -xi, v = 0, and let x_1, ..., x_4 be the next iterates. The map sends
    -xi, 0, x_1, x_2, x_3 to 0, x_1, x_2, x_3, x_4, so each pair of inputs r_i, r_j with
    outputs s_i, s_j satisfies C_ij = |s_i - s_j|^2 - q^2 |r_i - r_j|^2 <= 0. N collects
    the coefficients of the identity, for V = (xi, x_1, x_2, x_3, x_4),

        bound + <xi, x_4> + sum m_ij C_ij  =  sum N_ab <V_a, V_b>.

    If every m_ij >= 0 and N is positive definite, then -<xi, x_4> <= bound.
    """
    q, bound, *multipliers = map(_exact, (q, bound, *multipliers))
    unit = [[Q(i == j) for j in range(5)] for i in range(5)]
    zero = [Q(0)] * 5
    inputs = [[-x for x in unit[0]], zero, unit[1], unit[2], unit[3]]
    outputs = [zero, unit[1], unit[2], unit[3], unit[4]]
    matrix = [[Q(0)] * 5 for _ in range(5)]
    matrix[0][0] = bound
    matrix[0][4] = matrix[4][0] = Q(1, 2)
    for (i, j), m in zip(combinations(range(5), 2), multipliers, strict=True):
        dr = [x - y for x, y in zip(inputs[i], inputs[j], strict=True)]
        ds = [x - y for x, y in zip(outputs[i], outputs[j], strict=True)]
        for a in range(5):
            for b in range(5):
                matrix[a][b] += m * (ds[a] * ds[b] - q * q * dr[a] * dr[b])
    return matrix


def leading_minors(matrix: list[list[Q]]) -> list[Q]:
    """Leading principal minors by exact elimination, stopping at the first zero."""
    rows = [[_exact(x) for x in row] for row in matrix]
    minors, product = [], Q(1)
    for k, row in enumerate(rows):
        product *= row[k]
        minors.append(product)
        if row[k] == 0:
            break
        for below in rows[k + 1 :]:
            factor = below[k] / row[k]
            below[k:] = [x - factor * y for x, y in zip(below[k:], row[k:], strict=True)]
    return minors


def threshold_bracket(width: Q = Q(1, 10**8)) -> tuple[Q, Q]:
    """Rational numbers around q_dagger, at most `width` apart."""
    if width <= 0:
        raise ValueError("width must be positive")
    low, high = BRACKET
    while high - low > width:
        middle = (low + high) / 2
        low, high = (middle, high) if sextic(middle) < 0 else (low, middle)
    return low, high


def verify(multipliers=FOURTH_STEP_MULTIPLIERS) -> list[Check]:
    """Recompute every rational comparison used in the proof of Theorem 3."""
    multipliers = tuple(multipliers)  # used twice below
    low, high = BRACKET
    minors = leading_minors(certificate_matrix(FOURTH_STEP_Q, FOURTH_STEP_BOUND, multipliers))
    witness = rotation_third_step(high, Q(1889, 10000))

    # From 4/5 on, the largest third-step motion is, by Theorem 2 at c = 1,
    #     psi(q) = q^2 / 2 + (9q^2 - 2)^(3/2) / 27 + 7 / 54.
    # The derivative of psi(q) - q is q (1 + sqrt(9q^2 - 2)) - 1. It is positive, because
    # 9q^2 - 2 > 1 and 2q > 1 already hold at 4/5.
    increasing = 9 * Q(4, 5) ** 2 - 2 > 1 and 2 * Q(4, 5) > 1

    # psi(q) <= q means 2 (9q^2 - 2)^(3/2) <= s(q). Both sides are positive from 4/5 to 1
    # (s is concave, so its end values are enough), so squaring them keeps the order, and
    # 27 P(q) = 4 (9q^2 - 2)^3 - s(q)^2. Both sides of this identity have degree 6, so
    # agreement at seven points proves it.
    def s(q: Q) -> Q:
        return 54 * q - 27 * q * q - 7

    third_step = min(s(Q(4, 5)), s(Q(1))) > 0 and all(
        27 * sextic(q) == 4 * (9 * q * q - 2) ** 3 - s(q) ** 2 for q in (Q(k, 7) for k in range(7))
    )
    # For 2/3 <= q <= 4/5 the bound `tail` needs q^8 - (2q - 1)(1 - q^2) <= 0. The second
    # derivative 56q^6 + 12q - 2 is positive from 2/3 on, so the end values are enough.
    start, end = Q(2, 3), Q(4, 5)
    third_tail = 56 * start**6 + 12 * start - 2 > 0 and all(
        q**8 - (2 * q - 1) * (1 - q * q) < 0 for q in (start, end)
    )

    return [
        Check(
            "threshold", f"P changes sign between {low} and {high}", sextic(low) < 0 < sextic(high)
        ),
        Check(
            "step 2",
            f"at most q^2 + 1/8 <= q for 1/2 <= q <= {high}",
            all(q * q + Q(1, 8) <= q for q in (Q(1, 2), high)),  # convex in q
        ),
        Check("step 3", "for q >= 4/5, at most q exactly when P(q) <= 0", third_step),
        Check(
            "step 3", "the motion minus q grows from 4/5 on, so P has one root there", increasing
        ),
        Check("step 3", f"a rotation with q = {high} moves back by {witness} > q", witness > high),
        Check(
            "step 4",
            f"at most {FOURTH_STEP_BOUND} for q <= {FOURTH_STEP_Q}, by a 5 x 5 certificate matrix",
            all(m >= 0 for m in multipliers) and len(minors) == 5 and min(minors) > 0,
        ),
        Check("steps 2, 3, ...", f"at most q for q <= {start}", start**3 <= 1 - start),
        Check("steps 3, 4, ...", f"at most q for {start} <= q <= {end}", third_tail),
        Check(
            "steps 4, 5, ...",
            f"at most {tail(FOURTH_STEP_BOUND, 4)} < {end} for q <= {FOURTH_STEP_BOUND}",
            tail(FOURTH_STEP_BOUND, 4) < end,
        ),
        Check(
            "steps 5, 6, ...",
            f"at most {tail(FOURTH_STEP_Q, 5)} < {FOURTH_STEP_BOUND} for q <= {FOURTH_STEP_Q}",
            tail(FOURTH_STEP_Q, 5) < FOURTH_STEP_BOUND,
        ),
        Check(
            "threshold",
            f"q_dagger < {high} < {FOURTH_STEP_Q}, so these cases leave no gap",
            high < FOURTH_STEP_Q,
        ),
    ]
