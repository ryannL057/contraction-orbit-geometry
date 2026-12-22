"""Guards for the directional ceiling map.

The ceiling is (q/(1-q)) / sup_k b_k(q, c). Every b_k is attained, so the
ceiling bounds the gain of any all-future directional law. These tests pin
the reproduction of the audited single-point values, the aligned edge where
the ceiling is exact, and the descriptive shape statements the Discussion
prints.
"""

import json
import math
import unittest
from pathlib import Path

import directional_ceiling as dc

HERE = Path(__file__).resolve().parent


class DirectionalCeilingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gap = json.loads((HERE / "artifacts/all_future_gap.json").read_text())

    def test_reproduces_the_audited_single_point_ceilings(self) -> None:
        # G-C0: same quantity as the Discussion's 1.80 / 1.93 / 2.11.
        for c in ("0.0", "0.09", "0.2"):
            expected = self.gap["per_angle"][c]["best_possible_gain"]
            value, _, k = dc.ceiling(dc.QBAR, float(c))
            self.assertAlmostEqual(value, expected, delta=3e-3, msg=c)
            self.assertEqual(k, self.gap["per_angle"][c]["argmax_horizon"], msg=c)

    def test_aligned_edge_is_exact_below_q_dagger(self) -> None:
        # G-C1: for c = 1 and q <= q_dagger the support is q (thm:all-future-backward),
        # so the ceiling equals 1/(1-q) and the worst horizon is the first step.
        for q in (0.1, 0.3, 0.5, 0.7, 0.8, 0.85):
            value, support, k = dc.ceiling(q, 1.0)
            self.assertLessEqual(abs(support - q), 1e-9, msg=q)
            self.assertAlmostEqual(value, 1 / (1 - q), delta=1e-8, msg=q)
            self.assertEqual(k, 1, msg=q)

    def test_aligned_edge_exceeds_q_above_q_dagger(self) -> None:
        # Above q_dagger the third-step rotation beats the first step, as the
        # theorem's witness says; the ceiling must then fall below 1/(1-q).
        for q in (0.86, 0.9, 0.95):
            value, support, k = dc.ceiling(q, 1.0)
            self.assertGreater(support, q + 1e-6, msg=q)
            self.assertLess(value, 1 / (1 - q), msg=q)
            self.assertGreaterEqual(k, 2, msg=q)

    def test_near_orthogonal_ceiling_stays_near_two(self) -> None:
        # G-C2: c <= 0.1 never buys more than 2.1 for q <= 0.95, and the
        # orthogonal column approaches its continuum limit from below.
        for q in (0.5, 0.7, 0.85, 0.903, 0.95):
            for c in (0.0, 0.05, 0.1):
                self.assertLess(dc.ceiling(q, c)[0], 2.1, msg=(q, c))
        limit = dc.limit_ceiling(0.0)
        self.assertTrue(1.88 <= limit <= 1.92, msg=limit)
        previous = 0.0
        for q in (0.5, 0.7, 0.85, 0.9, 0.95, 0.98):
            value = dc.ceiling(q, 0.0)[0]
            self.assertGreater(value, previous, msg=q)
            self.assertLess(value, limit, msg=q)
            previous = value

    def test_worst_rotation_horizon_moves_later_as_alignment_drops(self) -> None:
        # G-C3: at the network factor the attained family peaks at step 5 when
        # aligned and at step 25 when orthogonal, never earlier as c decreases.
        horizons = [dc.ceiling(dc.QBAR, c)[2] for c in (1.0, 0.9, 0.7, 0.5, 0.3, 0.1, 0.0)]
        self.assertEqual(horizons[0], 5)
        self.assertEqual(horizons[-1], 25)
        self.assertEqual(horizons, sorted(horizons))

    def test_ceiling_is_monotone_in_both_arguments(self) -> None:
        # G-C4 on a coarse sub-grid; the artifact audit checks the full grid.
        qs = (0.3, 0.5, 0.7, 0.9)
        cs = (0.0, 0.25, 0.5, 0.75, 1.0)
        table = {(q, c): dc.ceiling(q, c)[0] for q in qs for c in cs}
        for q in qs:
            for lo, hi in zip(cs, cs[1:]):
                self.assertLessEqual(table[(q, lo)], table[(q, hi)] + 1e-9, msg=(q, lo, hi))
        for c in cs:
            for lo, hi in zip(qs, qs[1:]):
                self.assertLessEqual(table[(lo, c)], table[(hi, c)] + 1e-9, msg=(c, lo, hi))

    def test_grid_truncation_omits_nothing_visible(self) -> None:
        # G-C5: the horizon count leaves a tail below the tolerance.
        for q in (0.5, 0.9, 0.98):
            k = dc.horizon_count(q)
            self.assertLessEqual(q ** (k + 1) / (1 - q), dc.TAIL_TOL)

    def test_artifact_matches_a_fresh_evaluation(self) -> None:
        record = json.loads((HERE / "artifacts/directional_ceiling.json").read_text())
        for q, c in ((0.5, 0.5), (0.9, 0.1), (0.98, 0.0), (0.85, 1.0)):
            cell = record["grid"][f"{q:.2f}"][f"{c:.2f}"]
            value, support, k = dc.ceiling(q, c)
            self.assertAlmostEqual(cell["ceiling"], value, delta=2e-3, msg=(q, c))
            self.assertEqual(cell["worst_rotation_horizon"], k, msg=(q, c))
        self.assertEqual(record["aligned_edge"]["worst_rotation_horizons"], [1])
        self.assertLess(record["near_orthogonal"]["max_ceiling_for_c_le_0.1_and_q_le_0.95"], 2.1)
        self.assertTrue(record["near_orthogonal"]["orthogonal_column_monotone"])


if __name__ == "__main__":
    unittest.main()
