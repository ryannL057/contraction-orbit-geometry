"""The exact certificate must hold as published and fail when it is altered."""

from fractions import Fraction

import numpy as np
import pytest

from contraction_orbits import support, threshold


def test_every_comparison_holds():
    assert all(check.holds for check in threshold.verify())


def test_certificate_matches_the_integers_printed_in_the_paper():
    matrix = threshold.certificate_matrix(
        threshold.FOURTH_STEP_Q, threshold.FOURTH_STEP_BOUND, threshold.FOURTH_STEP_MULTIPLIERS
    )
    printed = [
        [14592, -1008, -4104, -11016, 24500],
        [-1008, 3741, -3789, 2683, -1421],
        [-4104, -3789, 6847, -1248, -5586],
        [-11016, 2683, -1248, 13602, -21511],
        [24500, -1421, -5586, -21511, 43512],
    ]
    assert [[49000 * x for x in row] for row in matrix] == printed
    minors = [14592, 53572608, 62963404992, 6792297213120, 6106503711280]
    assert threshold.leading_minors(printed) == minors
    assert threshold.leading_minors(np.array(printed)) == minors


@pytest.mark.parametrize("position", range(10))
def test_an_altered_multiplier_is_rejected(position):
    altered = list(threshold.FOURTH_STEP_MULTIPLIERS)
    altered[position] = -altered[position]
    assert not all(check.holds for check in threshold.verify(altered))


def test_a_negative_multiplier_is_rejected_although_the_matrix_is_positive_definite():
    multipliers = [Fraction(m, 1000) for m in (334, 11, 74, 356, 418, -1, 11, 496, 46, 595)]
    matrix = threshold.certificate_matrix(
        threshold.FOURTH_STEP_Q, threshold.FOURTH_STEP_BOUND, multipliers
    )
    assert min(threshold.leading_minors(matrix)) > 0
    for given in (multipliers, iter(multipliers)):
        failed = [check for check in threshold.verify(given) if not check.holds]
        assert [check.subject for check in failed] == ["step 4"]


@pytest.mark.parametrize(
    "first",
    [0.2901546289708433, np.float32(0.2901546289708433), Fraction(np.int64(291), 1000)],
)
def test_multipliers_are_checked_exactly_whatever_their_type(first):
    # The last minor is negative, for example -1e-22 in the first case. Floating-point numbers
    # and NumPy's 64-bit integers would lose the sign.
    failed = [
        check
        for check in threshold.verify([first, *threshold.FOURTH_STEP_MULTIPLIERS[1:]])
        if not check.holds
    ]
    assert [check.subject for check in failed] == ["step 4"]


def test_a_certificate_that_stops_below_the_threshold_is_rejected(monkeypatch):
    # The matrix stays positive definite here, but q_dagger lies outside its range.
    monkeypatch.setattr(threshold, "FOURTH_STEP_Q", Fraction(21, 25))
    failed = [check for check in threshold.verify() if not check.holds]
    assert [check.subject for check in failed] == ["threshold"]


def test_a_singular_matrix_is_not_positive_definite():
    ones = [[Fraction(1)] * 3 for _ in range(3)]
    assert threshold.leading_minors(ones) == [1, 0]


def test_the_bracket_needs_a_positive_width():
    with pytest.raises(ValueError, match="positive"):
        threshold.threshold_bracket(0)


def test_threshold_separates_the_two_regimes():
    low, high = threshold.threshold_bracket()
    assert Fraction(85316952, 10**8) < low < high < Fraction(85316954, 10**8)
    below, above = float(low) - 1e-6, float(high) + 1e-6
    assert max(support(below, 1, 2), support(below, 1, 3)) < below
    assert support(above, 1, 2) < above < support(above, 1, 3)  # the third step crosses first
